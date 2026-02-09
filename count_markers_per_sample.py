#!/usr/bin/env python3
"""
Count markers (bacteria) per sample from split 16S comprehensive dataset.
Reads part1 and part2, merges them, counts non-zero bacteria per sample.
"""

import numpy as np

print("="*80)
print("COUNTING MARKERS PER SAMPLE")
print("16S Comprehensive Dataset (Part1 + Part2)")
print("="*80)

# Load Part 1
print("\nLoading Part 1...")
with open('romano_2025_16s_comprehensive_part1_top_performers.tsv', 'r') as f:
    lines_part1 = f.readlines()

header_part1 = lines_part1[0].strip().split('\t')
bacteria_part1 = header_part1[3:]  # Skip Sample_ID, Study, PD_flag

print(f"Part 1: {len(bacteria_part1)} bacteria")

# Parse Part 1
samples_part1 = []
studies_part1 = []
pd_flags_part1 = []
abundance_part1 = []

for line in lines_part1[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header_part1):
        continue
    samples_part1.append(fields[0])
    studies_part1.append(fields[1])
    pd_flags_part1.append(int(fields[2]))
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_part1.append(abundances)

abundance_part1 = np.array(abundance_part1)

print(f"Part 1 loaded: {len(samples_part1)} samples × {len(bacteria_part1)} bacteria")

# Load Part 2
print("\nLoading Part 2...")
with open('romano_2025_16s_comprehensive_part2_top_performers.tsv', 'r') as f:
    lines_part2 = f.readlines()

header_part2 = lines_part2[0].strip().split('\t')
bacteria_part2 = header_part2[3:]

print(f"Part 2: {len(bacteria_part2)} bacteria")

# Parse Part 2
samples_part2 = []
abundance_part2 = []

for line in lines_part2[1:]:
    fields = line.strip().split('\t')
    if len(fields) < len(header_part2):
        continue
    samples_part2.append(fields[0])
    abundances = [float(x) if x else 0.0 for x in fields[3:]]
    abundance_part2.append(abundances)

abundance_part2 = np.array(abundance_part2)

print(f"Part 2 loaded: {len(samples_part2)} samples × {len(bacteria_part2)} bacteria")

# Verify samples match
print("\nVerifying samples match between Part 1 and Part 2...")
if samples_part1 != samples_part2:
    print("WARNING: Sample order differs between parts!")
    # Could create a mapping here, but assuming they're in the same order
else:
    print("✓ Samples match")

# Merge abundances
print("\nMerging datasets...")
abundance_merged = np.concatenate([abundance_part1, abundance_part2], axis=1)

total_bacteria = abundance_merged.shape[1]
print(f"Merged: {len(samples_part1)} samples × {total_bacteria} bacteria")
print(f"  Part 1 contributed: {len(bacteria_part1)} bacteria")
print(f"  Part 2 contributed: {len(bacteria_part2)} bacteria")

# Count markers per sample
print("\nCounting markers (non-zero bacteria) per sample...")
marker_counts = np.sum(abundance_merged > 0, axis=1)

print(f"Marker counts calculated for {len(marker_counts)} samples")
print(f"  Min markers: {np.min(marker_counts)}")
print(f"  Max markers: {np.max(marker_counts)}")
print(f"  Mean markers: {np.mean(marker_counts):.1f}")
print(f"  Median markers: {np.median(marker_counts):.1f}")

# Calculate by group
pd_mask = np.array(pd_flags_part1) == 1
hc_mask = np.array(pd_flags_part1) == 0

pd_counts = marker_counts[pd_mask]
hc_counts = marker_counts[hc_mask]

print(f"\nPD samples (n={len(pd_counts)}):")
print(f"  Mean markers: {np.mean(pd_counts):.1f}")
print(f"  Median markers: {np.median(pd_counts):.1f}")

print(f"\nHC samples (n={len(hc_counts)}):")
print(f"  Mean markers: {np.mean(hc_counts):.1f}")
print(f"  Median markers: {np.median(hc_counts):.1f}")

# Save to TSV
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

output_file = 'marker_counts_per_sample.tsv'
with open(output_file, 'w') as f:
    # Header
    f.write("Sample_ID\tStudy\tPD_flag\tMarker_Count\n")

    # Data
    for i in range(len(samples_part1)):
        f.write(f"{samples_part1[i]}\t{studies_part1[i]}\t{pd_flags_part1[i]}\t{marker_counts[i]}\n")

print(f"✓ Saved: {output_file}")

print("\n" + "="*80)
print("MARKER COUNTING COMPLETE")
print("="*80)
print(f"\nOutput: {output_file}")
print(f"  {len(samples_part1)} samples")
print(f"  Each sample counted against {total_bacteria} total bacteria")
print(f"  Mean markers per sample: {np.mean(marker_counts):.1f}")
