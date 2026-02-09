#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import numpy as np

def load_robustness_data(impact_file):
    """Load robustness (weighted consistency) from biomarker_impact_scores.tsv"""
    print(f"Loading robustness data from {impact_file}...")
    df = pd.read_csv(impact_file, sep='\t')

    # Create dictionary mapping biomarker -> weighted_consistency
    robustness_dict = {}
    for idx, row in df.iterrows():
        biomarker = row['Biomarker']
        weighted_consistency = row['Weighted_Consistency']
        robustness_dict[biomarker] = weighted_consistency

    print(f"Loaded robustness data for {len(robustness_dict)} biomarkers")
    return robustness_dict

def create_scatterplot_data(file_path, robustness_dict):
    """Extract biomarker and family data from the file with robustness"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    # Dictionary to store counts for each biomarker and family
    biomarker_data = {}
    family_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 2 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]
        family_col = df.columns[i + 2]

        # Determine category type from column name
        category_name = biomarker_col

        if 'Healthy' in category_name:
            category_type = 'Healthy'
        elif 'PD' in category_name:
            category_type = 'PD'
        elif 'Mixed' in category_name:
            category_type = 'Mixed'
        else:
            continue

        # Skip Mixed categories
        if category_type == 'Mixed':
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            family = row[family_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                # Process biomarker
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {
                        'Healthy': 0,
                        'PD': 0,
                        'robustness': None
                    }
                biomarker_data[biomarker][category_type] += int(count)

                # Get robustness - try with and without g__ prefix
                biomarker_clean = biomarker.replace('g__', '')
                if biomarker_clean in robustness_dict:
                    biomarker_data[biomarker]['robustness'] = robustness_dict[biomarker_clean]
                elif biomarker in robustness_dict:
                    biomarker_data[biomarker]['robustness'] = robustness_dict[biomarker]

                # Process family (skip Unknown)
                if pd.notna(family) and family != 'Unknown':
                    if family not in family_data:
                        family_data[family] = {
                            'Healthy': 0,
                            'PD': 0,
                            'genera': set(),
                            'robustness_values': []
                        }
                    family_data[family][category_type] += int(count)
                    family_data[family]['genera'].add(biomarker.replace('g__', ''))

                    # Add robustness to family
                    if biomarker_data[biomarker]['robustness'] is not None:
                        family_data[family]['robustness_values'].append(
                            biomarker_data[biomarker]['robustness']
                        )

    # Calculate average robustness for families
    for family in family_data:
        if family_data[family]['robustness_values']:
            family_data[family]['avg_robustness'] = np.mean(family_data[family]['robustness_values'])
        else:
            family_data[family]['avg_robustness'] = None

    return biomarker_data, family_data

def create_static_plots(biomarker_data, family_data, prefix):
    """Create static matplotlib scatterplots colored by robustness"""

    # Biomarker plot
    print(f"\nCreating static biomarker scatterplot for {prefix}...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    robustness_scores = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        robustness_scores.append(counts['robustness'] if counts['robustness'] is not None else 0)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Create scatter plot with robustness colors (0-1 scale)
    scatter = ax.scatter(pd_counts, healthy_counts, c=robustness_scores,
                        cmap='viridis', alpha=0.7, s=100,
                        edgecolors='black', linewidth=0.5,
                        vmin=0, vmax=1)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Robustness (Weighted Consistency)\n(0 = Low, 1 = High)',
                   rotation=270, labelpad=30, fontsize=12, fontweight='bold')

    # Add labels for top biomarkers
    total_counts = [h + p for h, p in zip(healthy_counts, pd_counts)]
    top_indices = sorted(range(len(total_counts)), key=lambda i: total_counts[i], reverse=True)[:15]

    for idx in top_indices:
        ax.annotate(biomarkers[idx], (pd_counts[idx], healthy_counts[idx]),
                   fontsize=8, alpha=0.7, xytext=(5, 5), textcoords='offset points')

    # Add diagonal line
    max_val = max(max(pd_counts), max(healthy_counts))
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

    ax.set_xlabel('PD-Associated Count', fontsize=14, fontweight='bold')
    ax.set_ylabel('Healthy-Associated Count', fontsize=14, fontweight='bold')
    ax.set_title(f'{prefix} Biomarkers: Colored by Robustness (Weighted Consistency)',
                fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Add stats
    with_scores = sum(1 for s in robustness_scores if s != 0)
    stats_text = f'Total biomarkers: {len(biomarkers)}\n'
    stats_text += f'With robustness data: {with_scores}\n'
    if with_scores > 0:
        valid_scores = [s for s in robustness_scores if s != 0]
        stats_text += f'Robustness range: {min(valid_scores):.3f} to {max(valid_scores):.3f}'

    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{prefix}_biomarkers_robustness_scatterplot.png', dpi=300, bbox_inches='tight')
    print(f"Saved {prefix}_biomarkers_robustness_scatterplot.png")
    plt.close()

    # Family plot
    print(f"\nCreating static family scatterplot for {prefix}...")
    families = []
    family_healthy = []
    family_pd = []
    family_robustness = []

    for family, counts in family_data.items():
        families.append(family)
        family_healthy.append(counts['Healthy'])
        family_pd.append(counts['PD'])
        family_robustness.append(counts['avg_robustness'] if counts['avg_robustness'] is not None else 0)

    fig, ax = plt.subplots(figsize=(12, 10))

    scatter = ax.scatter(family_pd, family_healthy, c=family_robustness,
                        cmap='viridis', alpha=0.7, s=100,
                        edgecolors='black', linewidth=0.5,
                        vmin=0, vmax=1)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Average Robustness (Weighted Consistency)\n(0 = Low, 1 = High)',
                   rotation=270, labelpad=30, fontsize=12, fontweight='bold')

    # Add labels for top families
    family_totals = [h + p for h, p in zip(family_healthy, family_pd)]
    top_family_indices = sorted(range(len(family_totals)), key=lambda i: family_totals[i], reverse=True)[:15]

    for idx in top_family_indices:
        ax.annotate(families[idx], (family_pd[idx], family_healthy[idx]),
                   fontsize=8, alpha=0.7, xytext=(5, 5), textcoords='offset points')

    max_val = max(max(family_pd), max(family_healthy))
    ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

    ax.set_xlabel('PD-Associated Count', fontsize=14, fontweight='bold')
    ax.set_ylabel('Healthy-Associated Count', fontsize=14, fontweight='bold')
    ax.set_title(f'{prefix} Families: Colored by Robustness (Weighted Consistency)',
                fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)

    with_scores = sum(1 for s in family_robustness if s != 0)
    stats_text = f'Total families: {len(families)}\n'
    stats_text += f'With robustness data: {with_scores}\n'
    if with_scores > 0:
        valid_scores = [s for s in family_robustness if s != 0]
        stats_text += f'Robustness range: {min(valid_scores):.3f} to {max(valid_scores):.3f}'

    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{prefix}_families_robustness_scatterplot.png', dpi=300, bbox_inches='tight')
    print(f"Saved {prefix}_families_robustness_scatterplot.png")
    plt.close()

def create_interactive_plots(biomarker_data, family_data, prefix):
    """Create interactive plotly scatterplots colored by robustness"""

    # Biomarker plot
    print(f"\nCreating interactive biomarker scatterplot for {prefix}...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    robustness_scores = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        robustness_scores.append(counts['robustness'] if counts['robustness'] is not None else 0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd_counts,
        y=healthy_counts,
        mode='markers',
        marker=dict(
            size=10,
            color=robustness_scores,
            colorscale='Viridis',
            cmin=0,
            cmax=1,
            colorbar=dict(
                title=dict(
                    text='Robustness<br>(Weighted Consistency)<br>(0 = Low, 1 = High)',
                    side='right'
                )
            ),
            line=dict(width=1, color='black')
        ),
        text=biomarkers,
        customdata=list(zip(biomarkers, healthy_counts, pd_counts, robustness_scores)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Robustness: %{customdata[3]:.3f}<br>' +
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

    with_scores = sum(1 for s in robustness_scores if s != 0)
    valid_scores = [s for s in robustness_scores if s != 0]
    stats_text = f'Total biomarkers: {len(biomarkers)}<br>'
    stats_text += f'With robustness data: {with_scores}<br>'
    if with_scores > 0:
        stats_text += f'Robustness range: {min(valid_scores):.3f} to {max(valid_scores):.3f}'

    fig.update_layout(
        title=dict(text=f'{prefix} Biomarkers: Colored by Robustness (Weighted Consistency)',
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

    fig.write_html(f'{prefix}_biomarkers_robustness_scatterplot_interactive.html')
    print(f"Saved {prefix}_biomarkers_robustness_scatterplot_interactive.html")

    # Family plot
    print(f"\nCreating interactive family scatterplot for {prefix}...")
    families = []
    family_healthy = []
    family_pd = []
    family_robustness = []
    genera_lists = []

    for family, counts in family_data.items():
        families.append(family)
        family_healthy.append(counts['Healthy'])
        family_pd.append(counts['PD'])
        family_robustness.append(counts['avg_robustness'] if counts['avg_robustness'] is not None else 0)
        genera_lists.append(', '.join(sorted(counts['genera'])))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=family_pd,
        y=family_healthy,
        mode='markers',
        marker=dict(
            size=10,
            color=family_robustness,
            colorscale='Viridis',
            cmin=0,
            cmax=1,
            colorbar=dict(
                title=dict(
                    text='Avg Robustness<br>(Weighted Consistency)<br>(0 = Low, 1 = High)',
                    side='right'
                )
            ),
            line=dict(width=1, color='black')
        ),
        text=families,
        customdata=list(zip(families, family_healthy, family_pd, family_robustness, genera_lists)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Avg Robustness: %{customdata[3]:.3f}<br>' +
                      'Genera: %{customdata[4]}<br>' +
                      '<extra></extra>',
        name='Families'
    ))

    max_val = max(max(family_pd), max(family_healthy))
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val],
        mode='lines',
        line=dict(color='black', width=1, dash='dash'),
        name='Equal counts',
        hoverinfo='skip'
    ))

    with_scores = sum(1 for s in family_robustness if s != 0)
    valid_scores = [s for s in family_robustness if s != 0]
    stats_text = f'Total families: {len(families)}<br>'
    stats_text += f'With robustness data: {with_scores}<br>'
    if with_scores > 0:
        stats_text += f'Robustness range: {min(valid_scores):.3f} to {max(valid_scores):.3f}'

    fig.update_layout(
        title=dict(text=f'{prefix} Families: Colored by Robustness (Weighted Consistency)',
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

    fig.write_html(f'{prefix}_families_robustness_scatterplot_interactive.html')
    print(f"Saved {prefix}_families_robustness_scatterplot_interactive.html")

# Load robustness data from Romano_part2
robustness_dict = load_robustness_data('../../Romano_part2/biomarker_impact_scores.tsv')

# Process 16S NO_WEIS data
print("\n" + "="*60)
print("Processing 16S NO_WEIS data")
print("="*60)
biomarker_data_16s, family_data_16s = create_scatterplot_data(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv',
    robustness_dict
)

print(f"\n16S NO_WEIS: {len(biomarker_data_16s)} biomarkers, {len(family_data_16s)} families")
create_static_plots(biomarker_data_16s, family_data_16s, '16S_NO_WEIS')
create_interactive_plots(biomarker_data_16s, family_data_16s, '16S_NO_WEIS')

# Process SMG data
print("\n" + "="*60)
print("Processing SMG data")
print("="*60)
biomarker_data_smg, family_data_smg = create_scatterplot_data(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    robustness_dict
)

print(f"\nSMG: {len(biomarker_data_smg)} biomarkers, {len(family_data_smg)} families")
create_static_plots(biomarker_data_smg, family_data_smg, 'SMG')
create_interactive_plots(biomarker_data_smg, family_data_smg, 'SMG')

print("\n" + "="*60)
print("Complete!")
print("="*60)
print("\nCreated 8 plots:")
print("  16S NO_WEIS:")
print("    - 16S_NO_WEIS_biomarkers_robustness_scatterplot.png")
print("    - 16S_NO_WEIS_families_robustness_scatterplot.png")
print("    - 16S_NO_WEIS_biomarkers_robustness_scatterplot_interactive.html")
print("    - 16S_NO_WEIS_families_robustness_scatterplot_interactive.html")
print("  SMG:")
print("    - SMG_biomarkers_robustness_scatterplot.png")
print("    - SMG_families_robustness_scatterplot.png")
print("    - SMG_biomarkers_robustness_scatterplot_interactive.html")
print("    - SMG_families_robustness_scatterplot_interactive.html")
