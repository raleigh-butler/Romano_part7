#!/usr/bin/env python3
"""
Create NO_WEIS Top Performers Dataset
Filters comprehensive_part1 to include only top 7 performing studies (excluding Weis)
Studies: Zhang, Jo, Petrov, Aho, Tan, Keshavarzian, Nishiwaki
"""

# Load the comprehensive part1 dataset
input_file = 'romano_2025_16s_comprehensive_part1_top_performers.tsv'
output_file = 'romano_2025_16s_top_performers_NO_WEIS.tsv'

print(f"Loading {input_file}...")

# Read file
with open(input_file, 'r') as f:
    lines = f.readlines()

header = lines[0].strip()
data_lines = lines[1:]

print(f"Original dataset: {len(data_lines)} samples")

# Top 7 studies (excluding Weis)
top_7_studies = {'Zhang', 'Jo', 'Petrov', 'Aho', 'Tan', 'Keshavarzian', 'Nishiwaki'}

# Filter lines
filtered_lines = [header + '\n']
study_counts = {}

for line in data_lines:
    fields = line.strip().split('\t')
    if len(fields) < 3:
        continue

    study = fields[1]  # Study_2 column

    if study in top_7_studies:
        filtered_lines.append(line)
        study_counts[study] = study_counts.get(study, 0) + 1

print(f"\nFiltered dataset (NO_WEIS): {len(filtered_lines) - 1} samples")
print(f"Studies included: {sorted(study_counts.keys())}")

# Count PD/HC per study
print("\nSamples per study:")
study_details = {}
for line in filtered_lines[1:]:
    fields = line.strip().split('\t')
    study = fields[1]
    pd_flag = fields[2]

    if study not in study_details:
        study_details[study] = {'total': 0, 'PD': 0, 'HC': 0}

    study_details[study]['total'] += 1
    if pd_flag == '1':
        study_details[study]['PD'] += 1
    else:
        study_details[study]['HC'] += 1

for study in sorted(study_details.keys()):
    details = study_details[study]
    print(f"  {study}: {details['total']} samples ({details['PD']} PD, {details['HC']} HC)")

# Count total PD/HC
total_pd = sum(d['PD'] for d in study_details.values())
total_hc = sum(d['HC'] for d in study_details.values())
total_samples = len(filtered_lines) - 1

# Save filtered dataset
print(f"\nSaving to {output_file}...")
with open(output_file, 'w') as f:
    f.writelines(filtered_lines)

print(f"\n✓ Created {output_file}")
print(f"  Total samples: {total_samples}")
print(f"  Total PD: {total_pd}")
print(f"  Total HC: {total_hc}")
print(f"  Features: {len(header.split(chr(9))) - 3} bacterial genera")
