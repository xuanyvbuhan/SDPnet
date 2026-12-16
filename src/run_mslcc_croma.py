"""Compare an official frozen CROMA Base adaptation on the MSLCC spatial protocol."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset

from audit_spatial_uncertainty import paired_interval
from diagnose_mslcc_cutout_control import RectangleOnly
from run_mslcc_experiments import MSLCCSourceDataset, batches, inputs, write_json
from score_mslcc_robustness import corrupt
from score_mslcc_target import TargetWindows
from summarize_mslcc_release import SEEDS, describe, read_json, sha256
from summarize_project2_results import ROOT, require, verify_files
from sweep_mslcc_source_routing import archive, bincount, regions
from train_project2_mslcc import IGNORE_INDEX, N_CLASSES, metrics_from_confusion


CHECKPOINT_SHA256 = '0238d814b53108f3574bf1ea240e38a0a6edd46173816d9a6962070561893b63'
CHECKS = ROOT / 'baselines' / 'source_checks_20261203'
CHANNEL_AUDIT = CHECKS / 'mslcc_public_asset_band_check_20261204.json'
PROTOCOLS = {'b2m': 'mslcc_berlin_to_munich_equal_class.json',
             'm2b': 'mslcc_munich_to_berlin_equal_class.json'}
METHODS = ('croma', 'rectangle', 'rectangle_sparse_local', 'mixed_learned_local')
CASES = ('clean', 'zero', 'observed_mean')
REGIONS = ('all', 'damaged', 'undamaged')
CANDIDATES = {'linear_001': ('linear', .001), 'spatial_0003': ('spatial', .0003),
              'spatial_001': ('spatial', .001)}
VIEWS = ('rectangle', 'clean', 'rectangle')
BLOCK = 768
SIZE = 96
GRID = 12
DIM = 768
RATIO = .01
HEAD_BATCH = 16
OPTICAL_SLOTS = (1, 2, 3, 7)


def head(kind):
    if kind == 'linear':
        return nn.Sequential(nn.Conv2d(DIM, N_CLASSES, 1), nn.Upsample(size=SIZE, mode='bilinear', align_corners=False))
    return nn.Sequential(
        nn.Conv2d(DIM, 128, 1), nn.GroupNorm(8, 128), nn.GELU(),
        nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
        nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
        nn.Conv2d(128, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
        nn.Conv2d(64, N_CLASSES, 1), nn.Upsample(size=SIZE, mode='bilinear', align_corners=False),
    )


def save_head(path, model):
    pending = path.with_suffix('.tmp')
    torch.save(model.state_dict(), pending)
    pending.replace(path)


def load_encoder(args):
    sys.path.insert(0, str(args.repo))
    from use_croma import PretrainedCROMA

    # The official model loads the same file for each submodule. Its public
    # implementation and weight file are used directly for this adaptation.
    model = PretrainedCROMA(pretrained_path=str(args.checkpoint), size='base', modality='both',
                            image_resolution=SIZE).to(args.device).eval().requires_grad_(False)
    model.attn_bias = model.attn_bias.to(args.device)
    return model


@torch.inference_mode()
def encode(model, optical, radar):
    # Source-trained z-scores map mean +/- 2 SD to the author's [0, 1] range.
    # A physically unavailable band uses the normalized midpoint.
    b = len(optical)
    rgbn = optical.new_full((b, 12, SIZE, SIZE), .5)
    rgbn[:, OPTICAL_SLOTS] = (optical / 4 + .5).clamp(0, 1)
    sar = torch.cat((torch.full_like(radar, .5), (radar / 4 + .5).clamp(0, 1)), 1)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=optical.is_cuda):
        features = model(SAR_images=sar, optical_images=rgbn)['joint_encodings']
    return features.transpose(1, 2).reshape(b, DIM, GRID, GRID).contiguous()


def fit_radar(train):
    count, total, square = 0, 0., 0.
    for tile in train.tiles:
        raw = train.sar[tile['y0']:tile['y1'], tile['x0']:tile['x1']]
        sample = np.log1p(raw[raw > 0].astype(np.float64))
        count += len(sample)
        total += sample.sum()
        square += np.square(sample).sum()
    require(count > 0 and square * count > total * total, 'No positive VH variation in source windows')
    return {'linear': train.sar_stats, 'log_mean': float(total / count),
            'log_sd': float(math.sqrt(square / count - (total / count) ** 2)), 'positive_source_pixels': count}


def batch_inputs(batch, stats, device):
    optical, sar, labels = inputs(batch, device)
    linear = stats['linear']
    log_sar = (sar * linear['std'][0] + linear['mean'][0]).clamp_min(0).log1p()
    return optical, (log_sar - stats['log_mean']) / stats['log_sd'], labels


def evaluation_views(optical, sar, batch, city):
    zero, _, mask = corrupt(optical, sar, batch['tile'], city, 'optical_box', .5)
    area = mask[:, None]
    means = zero.sum((-2, -1), keepdim=True) / (~area).sum((-2, -1), keepdim=True)
    return (optical, zero, torch.where(area, means, optical)), mask


def make_features(folder, split, data, model, stats, args):
    folder.mkdir(parents=True, exist_ok=True)
    seal_path = folder / f'{split}_cache.json'
    if seal_path.exists():
        verify_files(folder, read_json(seal_path))
        return
    names = ('clean', 'rectangle') if split == 'train' else CASES
    maps = {name: np.lib.format.open_memmap(folder / f'{split}_{name}.npy', mode='w+', dtype='float16',
                                          shape=(len(data), DIM, GRID, GRID)) for name in names}
    labels = np.empty((len(data), SIZE, SIZE), dtype=np.uint8) if split == 'val' else None
    offset, start = 0, time.perf_counter()
    augmenter = RectangleOnly(1, 'fixed').to(args.device)
    for i, batch in enumerate(batches(data, args.batch_size, args.device)):
        optical, sar, truth = batch_inputs(batch, stats, args.device)
        stop = offset + len(optical)
        if split == 'train':
            torch.manual_seed(9803000 + i)
            aug_optical, aug_sar = augmenter(optical, sar)
            views = ((optical, sar), (aug_optical, aug_sar))
        else:
            optical_views, _ = evaluation_views(optical, sar, batch, data.city)
            views = tuple((optical_view, sar) for optical_view in optical_views)
            labels[offset:stop] = truth.cpu().numpy()
        for name, (opt, rad) in zip(names, views, strict=True):
            value = encode(model, opt, rad)
            maps[name][offset:stop] = value.to(dtype=torch.float16, device='cpu').numpy()
        offset = stop
        if (i + 1) % 25 == 0 or stop == len(data):
            speed = offset / (time.perf_counter() - start)
            print(f'{folder.name}/{split} encoder cache {offset}/{len(data)} at {speed:.1f} windows/s', flush=True)
    require(offset == len(data), f'Incomplete cached split: {folder}/{split}')
    for matrix in maps.values():
        matrix.flush()
    files = [f'{split}_{name}.npy' for name in names]
    if labels is not None:
        np.save(folder / 'val_labels.npy', labels, allow_pickle=False)
        files.append('val_labels.npy')
    write_json(seal_path, {name: sha256(folder / name) for name in files})


def sparse_targets(dataset, frozen):
    # The cache is ordered by source training tile, shared across seeds.
    labels = np.full((len(dataset), SIZE, SIZE), IGNORE_INDEX, dtype=np.uint8)
    for index, tile in enumerate(dataset.tiles):
        selected = dataset.selected_by_tile.get(dataset.tile_ids[index])
        if selected is None:
            continue
        values = dataset.labels[tile['y0']:tile['y1'], tile['x0']:tile['x1']]
        labels[index].reshape(-1)[selected] = values.reshape(-1)[selected]
    valid = labels != IGNORE_INDEX
    expected = frozen['source_mask']
    class_counts = np.bincount(labels[valid], minlength=N_CLASSES)
    require(int(valid.sum()) == expected['selected_pixels'] and class_counts.tolist() == list(expected['class_counts'].values()),
            'Incorrect sparse label support')
    return labels, np.flatnonzero(valid.any((1, 2)))


@torch.inference_mode()
def validate(model, cached, truth, batch_size, device):
    model.eval()
    results = {}
    for case in CASES:
        matrix = np.zeros((N_CLASSES, N_CLASSES), np.int64)
        for start in range(0, len(truth), batch_size):
            slc = slice(start, start + batch_size)
            features = torch.as_tensor(np.array(cached[case][slc]), device=device, dtype=torch.float32)
            prediction = model(features).argmax(1).cpu().numpy()
            target = truth[slc]
            valid = target != IGNORE_INDEX
            codes = target[valid] * N_CLASSES + prediction[valid]
            matrix += np.bincount(codes, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
        results[case] = metrics_from_confusion(matrix)
    return results


def fit_heads(folder, root, protocol, args):
    cached_train = {name: np.load(folder / f'train_{name}.npy', mmap_mode='r') for name in set(VIEWS)}
    cached_val = {name: np.load(folder / f'val_{name}.npy', mmap_mode='r') for name in CASES}
    truth = np.load(folder / 'val_labels.npy', mmap_mode='r')
    all_scores, seals = {}, {}
    for seed in SEEDS:
        job = folder / f's{seed}'
        job.mkdir(exist_ok=True)
        seal = job / 'head_cache.json'
        if not seal.exists():
            dataset = MSLCCSourceDataset(root, protocol, 'train', RATIO, seed)
            frozen = next(row for row in protocol['runs'] if row['ratio'] == RATIO and row['seed'] == seed)
            labels, supported = sparse_targets(dataset, frozen)
            torch.manual_seed(seed)
            models = {name: head(kind).to(args.device) for name, (kind, _) in CANDIDATES.items()}
            models['spatial_001'].load_state_dict(models['spatial_0003'].state_dict())
            optimizers = {name: torch.optim.AdamW(model.parameters(), lr=CANDIDATES[name][1], weight_decay=1e-4)
                          for name, model in models.items()}
            files = ['validation.json']
            result = {'mask_sha256': frozen['source_mask']['mask_sha256'], 'labelled_windows': len(supported),
                      'distinct_train_labels': int((labels != IGNORE_INDEX).sum()), 'candidates': {}}
            del dataset
            for epoch, view in enumerate(VIEWS, 1):
                for name, model in models.items():
                    model.train()
                order = np.random.default_rng(seed + epoch * 1000).permutation(supported)
                for start in range(0, len(order), HEAD_BATCH):
                    indices = order[start:start + HEAD_BATCH]
                    x = torch.as_tensor(cached_train[view][indices], device=args.device, dtype=torch.float32)
                    y = torch.as_tensor(labels[indices], device=args.device, dtype=torch.int64)
                    for name, model in models.items():
                        optimizers[name].zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(x), y, ignore_index=IGNORE_INDEX)
                        loss.backward()
                        optimizers[name].step()
                for name, model in models.items():
                    key = f'{name}_e{epoch}'
                    scores = validate(model, cached_val, truth, args.batch_size, args.device)
                    value = .5 * scores['clean']['miou'] + .25 * (scores['zero']['miou'] + scores['observed_mean']['miou'])
                    filename = f'{key}.pt'
                    save_head(job / filename, model)
                    files.append(filename)
                    result['candidates'][key] = {'scores': scores, 'objective': value, 'head': CANDIDATES[name][0],
                                                 'epoch': epoch, 'lr': CANDIDATES[name][1],
                                                 'parameters': sum(p.numel() for p in model.parameters()),
                                                 'optimizer_updates': epoch * math.ceil(len(supported) / HEAD_BATCH),
                                                 'seen_train_labels': epoch * result['distinct_train_labels']}
                    print(f'{folder.name}/s{seed}/{key} source objective {100 * value:.3f}', flush=True)
            write_json(job / 'validation.json', result)
            write_json(seal, {name: sha256(job / name) for name in files})
        verify_files(job, read_json(seal))
        seals[f's{seed}/head_cache.json'] = sha256(seal)
        all_scores[seed] = read_json(job / 'validation.json')['candidates']
    averages = {key: float(np.mean([record[key]['objective'] for record in all_scores.values()]))
                for key in all_scores[SEEDS[0]]}
    selected = max(averages, key=averages.get)
    write_json(folder / 'selection.json', {'selected': selected, 'head': all_scores[SEEDS[0]][selected]['head'],
                                          'mean_source_validation': averages})
    return seals


@torch.inference_mode()
def score_target(data, model, heads, stats, args):
    keys = list(dict.fromkeys((tile['y0'] // BLOCK, tile['x0'] // BLOCK) for tile in data.tiles))
    block_index = {key: i for i, key in enumerate(keys)}
    counts = np.zeros((len(CASES), len(heads), len(REGIONS), len(keys), N_CLASSES, N_CLASSES), dtype=np.int64)
    done = 0
    for i, batch in enumerate(batches(data, args.batch_size, args.device)):
        optical, sar, target = batch_inputs(batch, stats, args.device)
        views, mask = evaluation_views(optical, sar, batch, data.city)
        labels, damage = target.cpu().numpy(), mask.cpu().numpy()
        blocks = [block_index[int(y) // BLOCK, int(x) // BLOCK] for y, x in
                  zip(batch['tile']['y0'].tolist(), batch['tile']['x0'].tolist(), strict=True)]
        for case, view in enumerate(views):
            encoded = encode(model, view, sar).to(torch.float16).float()
            for seed_index, decoder in enumerate(heads):
                pred = decoder(encoded).argmax(1).cpu().numpy()
                for j, block in enumerate(blocks):
                    valid = labels[j] != IGNORE_INDEX
                    affected = damage[j][valid] if case else np.zeros(int(valid.sum()), dtype=bool)
                    counts[case, seed_index, :, block] += regions(bincount(labels[j][valid], pred[j][valid], affected))
        done += len(optical)
        if (i + 1) % 25 == 0 or done == len(data):
            print(f'{data.city}/target {done}/{len(data)}', flush=True)
    return counts, keys


def summary(direction, counts, keys):
    rectangle = ROOT / 'ablations' / 'mslcc_sparse_routing_20261204'
    mixed = ROOT / 'ablations' / 'mslcc_mixed_fill_batch32_20261204'
    area = ROOT / 'ablations' / 'mslcc_area_target_20261204'
    verify_files(rectangle, read_json(rectangle / 'target_freeze.json'))
    verify_files(mixed, read_json(mixed / 'target_freeze.json'))
    raw = []
    for i, seed in enumerate(SEEDS):
        key = f'{direction}/1p0_s{seed}'
        expected = read_json(area / key / 'freeze.json')['inputs']['coords']
        require(keys == expected, f'Block order differs from historical MSLCC controls: {key}')
        for folder, filename, seal in ((rectangle, 'target_counts.npz', 'target_freeze.json'),
                                       (mixed, 'counts.npz', 'target.json')):
            record = read_json(folder / key / seal)
            verify_files(folder / key, record.get('outputs', {filename: record.get('counts_sha256')}))
        with np.load(rectangle / key / 'target_counts.npz', allow_pickle=False) as base:
            controls = base['counts'][:, (0, 3)]
        with np.load(mixed / key / 'counts.npz', allow_pickle=False) as base:
            complete = base['counts'][:, (10,)]
        raw.append(np.concatenate((counts[:, i:i+1], controls, complete), axis=1))
    matrix = np.stack(raw, axis=0)
    result = {}
    for i, case in enumerate(CASES):
        result[case] = {}
        for j, region in enumerate(REGIONS[:1] if not i else REGIONS):
            spatial = matrix[:, i, :, j]
            per_seed = {str(seed): {name: metrics_from_confusion(spatial[s, m].sum(0))
                                   for m, name in enumerate(METHODS)} for s, seed in enumerate(SEEDS)}
            result[case][region] = {
                'per_seed': per_seed,
                'metrics': {name: {metric: describe({seed: row[name][metric] for seed, row in per_seed.items()})
                                   for metric in ('miou', 'oa', 'macro_f1')} for name in METHODS},
                'spatial_intervals': paired_interval(spatial, METHODS, [(name, 'croma') for name in METHODS[1:]]),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--stage', required=True, choices=('source', 'target', 'verify'))
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--data', type=Path, default=Path('D:/datasets/MSLCC/extracted/multi_sensor_landcover_classification'))
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    args.device = torch.device('cuda')
    torch.set_num_threads(args.threads)
    require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA with bfloat16 is required')
    require(sha256(args.checkpoint) == CHECKPOINT_SHA256, 'Official CROMA Base SHA-256 differs')
    args.out.mkdir(parents=True, exist_ok=True)
    plan = {'scope': 'Official checkpoint, frozen joint features, source-tuned downstream head at 1%',
            'preprocessing': 'Map B02/B03/B04/B08 and log(1+VH) into their official channel positions. '
                             'Use source-training means and standard deviations. Fill unseen bands and VV at 0.5.',
            'geography': 'MSLCC historical targets. SSL4EO-S12 original pretraining overlap is not ruled out.',
            'selection': 'Mean of 50% clean, 25% zero and 25% observed-mean mIoU on dense source validation, across seeds',
            'augmentation': 'Two cached source inputs per window. The rectangle view uses matching rectangular '
                            'event distribution and new deterministic draws, independently of sparse-mask seed.',
            'validation_labels': 'Dense source validation labels used for all head/epoch selection',
            'seeds': list(SEEDS), 'source_caches': list(VIEWS), 'candidates': {k: list(v) for k, v in CANDIDATES.items()},
            'cases': list(CASES), 'checkpoint_sha256': CHECKPOINT_SHA256, 'encoder_sha256': sha256(args.repo / 'use_croma.py'),
            'channel_audit_sha256': sha256(CHANNEL_AUDIT), 'script_sha256': sha256(Path(__file__)),
            'protocols': {d: sha256(ROOT / 'protocols' / name) for d, name in PROTOCOLS.items()},
            'pytorch': str(torch.__version__), 'encoder_precision': 'bfloat16 autocast, cached float16 features',
            'batch_size': args.batch_size, 'head_batch_size': HEAD_BATCH, 'threads': args.threads}
    plan_path = args.out / 'plan.json'
    if plan_path.exists():
        require(read_json(plan_path) == plan, 'The saved CROMA adapter plan differs')
    else:
        require(args.stage == 'source', 'Complete source training first')
        write_json(plan_path, plan)
    encoder = load_encoder(args) if args.stage != 'verify' else None
    source_freeze = args.out / 'source_freeze.json'
    if args.stage != 'source':
        verify_files(args.out, read_json(source_freeze))
    source_hashes = {'plan.json': sha256(plan_path)}
    target_hashes, results = {}, {}
    for direction, filename in PROTOCOLS.items():
        folder = args.out / direction
        folder.mkdir(exist_ok=True)
        protocol = read_json(ROOT / 'protocols' / filename)
        manifest = read_json(ROOT / 'protocols' / 'mslcc_dataset_manifest.json')['files']
        city = protocol['source_city' if args.stage == 'source' else 'target_city']
        data_hashes = {row['relative_path']: row['sha256'] for row in manifest
                       if city.lower() in row['relative_path'].lower()}
        require(len(data_hashes) == 3, f'Incomplete data checksum manifest for {city}')
        verify_files(args.data, data_hashes)
        stats_path = folder / 'preprocessing.json'
        if args.stage == 'source':
            train = MSLCCSourceDataset(args.data, protocol, 'train', RATIO, SEEDS[0])
            stats = fit_radar(train) if not stats_path.exists() else read_json(stats_path)
            write_json(stats_path, stats)
            make_features(folder, 'train', Subset(train, range(len(train))), encoder, stats, args)
            del train
            val = MSLCCSourceDataset(args.data, protocol, 'val', RATIO, SEEDS[0])
            make_features(folder, 'val', val, encoder, stats, args)
            del val
            head_seals = fit_heads(folder, args.data, protocol, args)
            files = ('preprocessing.json', 'train_cache.json', 'val_cache.json', 'selection.json')
            source_hashes.update({f'{direction}/{key}': digest for key, digest in head_seals.items()})
            source_hashes.update({f'{direction}/{key}': sha256(folder / key) for key in files})
            continue
        selection = read_json(folder / 'selection.json')
        score = folder / 'target_counts.npz'
        target_seal = folder / 'target.json'
        if not target_seal.exists():
            require(args.stage == 'target', f'Missing target scores: {direction}')
            heads = []
            for seed in SEEDS:
                source = folder / f's{seed}'
                weight = f"{selection['selected']}.pt"
                verify_files(source, {weight: read_json(source / 'head_cache.json')[weight]})
                model = head(selection['head']).to(args.device).eval()
                model.load_state_dict(torch.load(source / weight, map_location=args.device, weights_only=True))
                heads.append(model)
            counts, coords = score_target(TargetWindows(args.data, protocol), encoder, heads, read_json(stats_path), args)
            archive(score, counts=counts, coords=np.array(coords))
            write_json(target_seal, {score.name: sha256(score)})
        verify_files(folder, read_json(target_seal))
        with np.load(score, allow_pickle=False) as payload:
            results[direction] = summary(direction, payload['counts'], payload['coords'].tolist())
        target_hashes[f'{direction}/{target_seal.name}'] = sha256(target_seal)
    if args.stage == 'source':
        if source_freeze.exists():
            require(read_json(source_freeze) == source_hashes, 'Previously sealed CROMA source outputs differ')
        else:
            write_json(source_freeze, source_hashes)
        print('Sealed both source selections and all downstream heads.', flush=True)
        return
    results_path = args.out / 'summary.json'
    final = args.out / 'target_freeze.json'
    if args.stage == 'verify':
        verify_files(args.out, read_json(final))
        require(read_json(results_path) == results, 'CROMA metrics differ when recalculated')
        print('Verified CROMA target confusions, historical controls, and paired metrics.', flush=True)
    else:
        write_json(results_path, results)
        write_json(final, {**target_hashes, 'summary.json': sha256(results_path),
                           source_freeze.name: sha256(source_freeze)})


if __name__ == '__main__':
    main()
