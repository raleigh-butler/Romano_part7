#!/usr/bin/env python3
import pandas as pd
import plotly.graph_objects as go
import numpy as np

def load_effect_size_data(enhanced_file):
    """Load effect size data from enhanced biomarker scores"""
    print(f"Loading effect size data from {enhanced_file}...")
    df = pd.read_csv(enhanced_file, sep='\t')

    # Create dictionary mapping biomarker -> effect_size
    effect_size_dict = {}
    for idx, row in df.iterrows():
        biomarker = row['Biomarker'].replace('g__', '')
        effect_size = row['Mean_Effect_Size']
        effect_size_dict[biomarker] = effect_size

    print(f"Loaded effect size data for {len(effect_size_dict)} biomarkers")
    return effect_size_dict

def create_scatterplot_data(file_path, effect_size_dict):
    """Extract biomarker data from the file with effect sizes"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 2 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]

        # Determine category type from column name
        if 'Healthy' in biomarker_col:
            category_type = 'Healthy'
        elif 'PD' in biomarker_col:
            category_type = 'PD'
        elif 'Mixed' in biomarker_col:
            category_type = 'Mixed'
        else:
            continue

        # Skip Mixed categories
        if category_type == 'Mixed':
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                # Process biomarker
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {
                        'Healthy': 0,
                        'PD': 0,
                        'effect_size': None
                    }
                biomarker_data[biomarker][category_type] += int(count)

                # Get effect size - try with and without g__ prefix
                biomarker_clean = biomarker.replace('g__', '')
                if biomarker_clean in effect_size_dict:
                    biomarker_data[biomarker]['effect_size'] = effect_size_dict[biomarker_clean]
                elif biomarker in effect_size_dict:
                    biomarker_data[biomarker]['effect_size'] = effect_size_dict[biomarker]

    return biomarker_data

def create_interactive_plot(biomarker_data, prefix):
    """Create interactive plotly scatterplot colored by effect size"""

    print(f"\nCreating interactive biomarker scatterplot for {prefix}...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    effect_sizes = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        effect_sizes.append(counts['effect_size'] if counts['effect_size'] is not None else 0)

    # Determine color scale range
    valid_effects = [e for e in effect_sizes if e != 0]
    if valid_effects:
        max_abs = max(abs(min(valid_effects)), abs(max(valid_effects)))
        vmin, vmax = -max_abs, max_abs
    else:
        vmin, vmax = -0.5, 0.5

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd_counts,
        y=healthy_counts,
        mode='markers',
        marker=dict(
            size=10,
            color=effect_sizes,
            colorscale='RdBu_r',  # Red = PD-elevated (positive), Blue = Healthy-elevated (negative)
            cmin=vmin,
            cmax=vmax,
            colorbar=dict(
                title=dict(
                    text='Effect Size<br>(Negative = Healthy-elevated<br>Positive = PD-elevated)',
                    side='right'
                )
            ),
            line=dict(width=1, color='black')
        ),
        text=biomarkers,
        customdata=list(zip(biomarkers, healthy_counts, pd_counts, effect_sizes)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Effect Size: %{customdata[3]:.4f}<br>' +
                      '<extra></extra>',
        name='Biomarkers'
    ))

    max_val = max(max(pd_counts), max(healthy_counts))
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val],
        mode='lines',
        line=dict(color='black', width=1, dash='dash'),
        name='Equal counts',
        hoverinfo='skip'
    ))

    with_scores = sum(1 for s in effect_sizes if s != 0)
    stats_text = f'Total biomarkers: {len(biomarkers)}<br>'
    stats_text += f'With effect size data: {with_scores}<br>'
    if with_scores > 0:
        stats_text += f'Effect size range: {min(valid_effects):.4f} to {max(valid_effects):.4f}'

    fig.update_layout(
        title=dict(text=f'{prefix} Biomarkers: Colored by Effect Size (Healthy vs PD Difference)',
                  font=dict(size=20), x=0.5, xanchor='center'),
        xaxis_title='PD-Associated Count',
        yaxis_title='Healthy-Associated Count',
        hovermode='closest',
        showlegend=True,
        width=1000,
        height=900,
        template='plotly_white'
    )

    fig.add_annotation(
        text=stats_text,
        xref='paper', yref='paper',
        x=0.98, y=0.02,
        xanchor='right', yanchor='bottom',
        bgcolor='wheat',
        bordercolor='black',
        borderwidth=1,
        borderpad=10,
        showarrow=False
    )

    fig.write_html(f'{prefix}_biomarkers_effectsize_scatterplot_interactive.html')
    print(f"Saved {prefix}_biomarkers_effectsize_scatterplot_interactive.html")

# Load effect size data from Romano_part2
effect_size_dict = load_effect_size_data('../../Romano_part2/high_performer_enhanced_biomarker_scores.tsv')

# Process 16S NO_WEIS data
print("\n" + "="*60)
print("Processing 16S NO_WEIS data")
print("="*60)
biomarker_data_16s = create_scatterplot_data(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv',
    effect_size_dict
)

print(f"\n16S NO_WEIS: {len(biomarker_data_16s)} biomarkers")
create_interactive_plot(biomarker_data_16s, '16S_NO_WEIS')

# Process SMG data
print("\n" + "="*60)
print("Processing SMG data")
print("="*60)
biomarker_data_smg = create_scatterplot_data(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    effect_size_dict
)

print(f"\nSMG: {len(biomarker_data_smg)} biomarkers")
create_interactive_plot(biomarker_data_smg, 'SMG')

print("\n" + "="*60)
print("Complete!")
print("="*60)
print("\nCreated files:")
print("  - 16S_NO_WEIS_biomarkers_effectsize_scatterplot_interactive.html")
print("  - SMG_biomarkers_effectsize_scatterplot_interactive.html")
