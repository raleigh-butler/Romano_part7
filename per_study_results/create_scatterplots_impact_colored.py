#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import numpy as np

def load_impact_scores(impact_file):
    """Load impact scores from biomarker_impact_scores.tsv"""
    print(f"Loading impact scores from {impact_file}...")
    df = pd.read_csv(impact_file, sep='\t')

    # Create dictionary mapping biomarker -> impact_score
    impact_dict = {}
    for idx, row in df.iterrows():
        biomarker = row['Biomarker']
        impact_score = row['Impact_Score']
        impact_dict[biomarker] = impact_score

    print(f"Loaded {len(impact_dict)} impact scores")
    return impact_dict

def create_scatterplot_data(file_path, impact_dict):
    """Extract biomarker and family data from the file with impact scores"""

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
                        'impact_score': None
                    }
                biomarker_data[biomarker][category_type] += int(count)

                # Get impact score - try with and without g__ prefix
                biomarker_clean = biomarker.replace('g__', '')
                if biomarker_clean in impact_dict:
                    biomarker_data[biomarker]['impact_score'] = impact_dict[biomarker_clean]
                elif biomarker in impact_dict:
                    biomarker_data[biomarker]['impact_score'] = impact_dict[biomarker]

                # Process family (skip Unknown)
                if pd.notna(family) and family != 'Unknown':
                    if family not in family_data:
                        family_data[family] = {
                            'Healthy': 0,
                            'PD': 0,
                            'genera': set(),
                            'impact_scores': []
                        }
                    family_data[family][category_type] += int(count)
                    family_data[family]['genera'].add(biomarker.replace('g__', ''))

                    # Add impact score to family
                    if biomarker_data[biomarker]['impact_score'] is not None:
                        family_data[family]['impact_scores'].append(
                            biomarker_data[biomarker]['impact_score']
                        )

    # Calculate average impact scores for families
    for family in family_data:
        if family_data[family]['impact_scores']:
            family_data[family]['avg_impact'] = np.mean(family_data[family]['impact_scores'])
        else:
            family_data[family]['avg_impact'] = None

    return biomarker_data, family_data

def create_static_plots(biomarker_data, family_data, prefix, impact_dict):
    """Create static matplotlib scatterplots colored by impact score"""

    # Biomarker plot
    print(f"\nCreating static biomarker scatterplot for {prefix}...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    impact_scores = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        impact_scores.append(counts['impact_score'] if counts['impact_score'] is not None else 0)

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Create scatter plot with impact score colors
    scatter = ax.scatter(pd_counts, healthy_counts, c=impact_scores,
                        cmap='RdYlGn', alpha=0.7, s=100,
                        edgecolors='black', linewidth=0.5,
                        vmin=-600, vmax=600)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Impact Score\n(Negative = PD, Positive = Healthy)',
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
    ax.set_title(f'{prefix} Biomarkers: Colored by Meta-Analysis Impact Score',
                fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Add stats
    with_scores = sum(1 for s in impact_scores if s != 0)
    stats_text = f'Total biomarkers: {len(biomarkers)}\n'
    stats_text += f'With impact scores: {with_scores}\n'
    stats_text += f'Impact range: {min(impact_scores):.1f} to {max(impact_scores):.1f}'

    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{prefix}_biomarkers_impact_scatterplot.png', dpi=300, bbox_inches='tight')
    print(f"Saved {prefix}_biomarkers_impact_scatterplot.png")
    plt.close()

    # Family plot
    print(f"\nCreating static family scatterplot for {prefix}...")
    families = []
    family_healthy = []
    family_pd = []
    family_impacts = []

    for family, counts in family_data.items():
        families.append(family)
        family_healthy.append(counts['Healthy'])
        family_pd.append(counts['PD'])
        family_impacts.append(counts['avg_impact'] if counts['avg_impact'] is not None else 0)

    fig, ax = plt.subplots(figsize=(12, 10))

    scatter = ax.scatter(family_pd, family_healthy, c=family_impacts,
                        cmap='RdYlGn', alpha=0.7, s=100,
                        edgecolors='black', linewidth=0.5,
                        vmin=-400, vmax=400)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Average Impact Score\n(Negative = PD, Positive = Healthy)',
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
    ax.set_title(f'{prefix} Families: Colored by Meta-Analysis Impact Score',
                fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)

    with_scores = sum(1 for s in family_impacts if s != 0)
    stats_text = f'Total families: {len(families)}\n'
    stats_text += f'With impact scores: {with_scores}\n'
    stats_text += f'Impact range: {min(family_impacts):.1f} to {max(family_impacts):.1f}'

    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='bottom', horizontalalignment='right',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{prefix}_families_impact_scatterplot.png', dpi=300, bbox_inches='tight')
    print(f"Saved {prefix}_families_impact_scatterplot.png")
    plt.close()

def create_interactive_plots(biomarker_data, family_data, prefix, impact_dict):
    """Create interactive plotly scatterplots colored by impact score"""

    # Biomarker plot
    print(f"\nCreating interactive biomarker scatterplot for {prefix}...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    impact_scores = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        impact_scores.append(counts['impact_score'] if counts['impact_score'] is not None else 0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd_counts,
        y=healthy_counts,
        mode='markers',
        marker=dict(
            size=10,
            color=impact_scores,
            colorscale='RdYlGn',
            cmin=-600,
            cmax=600,
            colorbar=dict(
                title=dict(
                    text='Impact Score<br>(Negative = PD<br>Positive = Healthy)',
                    side='right'
                )
            ),
            line=dict(width=1, color='black')
        ),
        text=biomarkers,
        customdata=list(zip(biomarkers, healthy_counts, pd_counts, impact_scores)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Impact Score: %{customdata[3]:.2f}<br>' +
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

    with_scores = sum(1 for s in impact_scores if s != 0)
    stats_text = f'Total biomarkers: {len(biomarkers)}<br>'
    stats_text += f'With impact scores: {with_scores}<br>'
    stats_text += f'Impact range: {min(impact_scores):.1f} to {max(impact_scores):.1f}'

    fig.update_layout(
        title=dict(text=f'{prefix} Biomarkers: Colored by Meta-Analysis Impact Score',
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

    fig.write_html(f'{prefix}_biomarkers_impact_scatterplot_interactive.html')
    print(f"Saved {prefix}_biomarkers_impact_scatterplot_interactive.html")

    # Family plot
    print(f"\nCreating interactive family scatterplot for {prefix}...")
    families = []
    family_healthy = []
    family_pd = []
    family_impacts = []
    genera_lists = []

    for family, counts in family_data.items():
        families.append(family)
        family_healthy.append(counts['Healthy'])
        family_pd.append(counts['PD'])
        family_impacts.append(counts['avg_impact'] if counts['avg_impact'] is not None else 0)
        genera_lists.append(', '.join(sorted(counts['genera'])))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=family_pd,
        y=family_healthy,
        mode='markers',
        marker=dict(
            size=10,
            color=family_impacts,
            colorscale='RdYlGn',
            cmin=-400,
            cmax=400,
            colorbar=dict(
                title=dict(
                    text='Avg Impact Score<br>(Negative = PD<br>Positive = Healthy)',
                    side='right'
                )
            ),
            line=dict(width=1, color='black')
        ),
        text=families,
        customdata=list(zip(families, family_healthy, family_pd, family_impacts, genera_lists)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Avg Impact Score: %{customdata[3]:.2f}<br>' +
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

    with_scores = sum(1 for s in family_impacts if s != 0)
    stats_text = f'Total families: {len(families)}<br>'
    stats_text += f'With impact scores: {with_scores}<br>'
    stats_text += f'Impact range: {min(family_impacts):.1f} to {max(family_impacts):.1f}'

    fig.update_layout(
        title=dict(text=f'{prefix} Families: Colored by Meta-Analysis Impact Score',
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

    fig.write_html(f'{prefix}_families_impact_scatterplot_interactive.html')
    print(f"Saved {prefix}_families_impact_scatterplot_interactive.html")

# Load impact scores from Romano_part2
impact_dict = load_impact_scores('../../Romano_part2/biomarker_impact_scores.tsv')

# Process 16S NO_WEIS data
print("\n" + "="*60)
print("Processing 16S NO_WEIS data")
print("="*60)
biomarker_data_16s, family_data_16s = create_scatterplot_data(
    '16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv',
    impact_dict
)

print(f"\n16S NO_WEIS: {len(biomarker_data_16s)} biomarkers, {len(family_data_16s)} families")
create_static_plots(biomarker_data_16s, family_data_16s, '16S_NO_WEIS', impact_dict)
create_interactive_plots(biomarker_data_16s, family_data_16s, '16S_NO_WEIS', impact_dict)

# Process SMG data
print("\n" + "="*60)
print("Processing SMG data")
print("="*60)
biomarker_data_smg, family_data_smg = create_scatterplot_data(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    impact_dict
)

print(f"\nSMG: {len(biomarker_data_smg)} biomarkers, {len(family_data_smg)} families")
create_static_plots(biomarker_data_smg, family_data_smg, 'SMG', impact_dict)
create_interactive_plots(biomarker_data_smg, family_data_smg, 'SMG', impact_dict)

print("\n" + "="*60)
print("Complete!")
print("="*60)
print("\nCreated 8 plots:")
print("  16S NO_WEIS:")
print("    - 16S_NO_WEIS_biomarkers_impact_scatterplot.png")
print("    - 16S_NO_WEIS_families_impact_scatterplot.png")
print("    - 16S_NO_WEIS_biomarkers_impact_scatterplot_interactive.html")
print("    - 16S_NO_WEIS_families_impact_scatterplot_interactive.html")
print("  SMG:")
print("    - SMG_biomarkers_impact_scatterplot.png")
print("    - SMG_families_impact_scatterplot.png")
print("    - SMG_biomarkers_impact_scatterplot_interactive.html")
print("    - SMG_families_impact_scatterplot_interactive.html")
