#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

def create_scatterplot_data(file_path):
    """Extract biomarker and family data from the file"""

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
                    biomarker_data[biomarker] = {'Healthy': 0, 'PD': 0}
                biomarker_data[biomarker][category_type] += int(count)

                # Process family (skip Unknown)
                if pd.notna(family) and family != 'Unknown':
                    if family not in family_data:
                        family_data[family] = {'Healthy': 0, 'PD': 0, 'genera': set()}
                    family_data[family][category_type] += int(count)
                    family_data[family]['genera'].add(biomarker.replace('g__', ''))

    return biomarker_data, family_data

def create_static_plots(biomarker_data, family_data, prefix):
    """Create static matplotlib scatterplots"""

    # Biomarker plot
    print("\nCreating static biomarker scatterplot...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    colors = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])

        if counts['Healthy'] > counts['PD']:
            colors.append('green')
        elif counts['PD'] > counts['Healthy']:
            colors.append('red')
        else:
            colors.append('gray')

    plt.figure(figsize=(12, 10))
    plt.scatter(pd_counts, healthy_counts, c=colors, alpha=0.6, s=100, edgecolors='black', linewidth=0.5)

    # Add labels for top biomarkers
    total_counts = [h + p for h, p in zip(healthy_counts, pd_counts)]
    top_indices = sorted(range(len(total_counts)), key=lambda i: total_counts[i], reverse=True)[:15]

    for idx in top_indices:
        plt.annotate(biomarkers[idx], (pd_counts[idx], healthy_counts[idx]),
                    fontsize=8, alpha=0.7, xytext=(5, 5), textcoords='offset points')

    max_val = max(max(pd_counts), max(healthy_counts))
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

    plt.xlabel('PD-Associated Count', fontsize=14, fontweight='bold')
    plt.ylabel('Healthy-Associated Count', fontsize=14, fontweight='bold')
    plt.title(f'{prefix} Biomarkers: Healthy vs PD Association (NO WEIS)', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', edgecolor='black', label='Healthy-dominant'),
        Patch(facecolor='red', edgecolor='black', label='PD-dominant'),
        Patch(facecolor='gray', edgecolor='black', label='Equal')
    ]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=12)

    healthy_dominant = sum(1 for c in colors if c == 'green')
    pd_dominant = sum(1 for c in colors if c == 'red')
    equal = sum(1 for c in colors if c == 'gray')

    stats_text = f'Total biomarkers: {len(biomarkers)}\n'
    stats_text += f'Healthy-dominant: {healthy_dominant}\n'
    stats_text += f'PD-dominant: {pd_dominant}\n'
    stats_text += f'Equal: {equal}'

    plt.text(0.98, 0.02, stats_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{prefix}_biomarkers_scatterplot_NO_WEIS.png', dpi=300, bbox_inches='tight')
    print(f"Saved {prefix}_biomarkers_scatterplot_NO_WEIS.png")
    plt.close()

    # Family plot
    print("\nCreating static family scatterplot...")
    families = []
    family_healthy = []
    family_pd = []
    family_colors = []

    for family, counts in family_data.items():
        families.append(family)
        family_healthy.append(counts['Healthy'])
        family_pd.append(counts['PD'])

        if counts['Healthy'] > counts['PD']:
            family_colors.append('green')
        elif counts['PD'] > counts['Healthy']:
            family_colors.append('red')
        else:
            family_colors.append('gray')

    plt.figure(figsize=(12, 10))
    plt.scatter(family_pd, family_healthy, c=family_colors, alpha=0.6, s=100, edgecolors='black', linewidth=0.5)

    # Add labels for top families
    family_totals = [h + p for h, p in zip(family_healthy, family_pd)]
    top_family_indices = sorted(range(len(family_totals)), key=lambda i: family_totals[i], reverse=True)[:15]

    for idx in top_family_indices:
        plt.annotate(families[idx], (family_pd[idx], family_healthy[idx]),
                    fontsize=8, alpha=0.7, xytext=(5, 5), textcoords='offset points')

    max_val = max(max(family_pd), max(family_healthy))
    plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

    plt.xlabel('PD-Associated Count', fontsize=14, fontweight='bold')
    plt.ylabel('Healthy-Associated Count', fontsize=14, fontweight='bold')
    plt.title(f'{prefix} Families: Healthy vs PD Association (NO WEIS)', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(handles=legend_elements, loc='upper left', fontsize=12)

    healthy_dominant_f = sum(1 for c in family_colors if c == 'green')
    pd_dominant_f = sum(1 for c in family_colors if c == 'red')
    equal_f = sum(1 for c in family_colors if c == 'gray')

    stats_text = f'Total families: {len(families)}\n'
    stats_text += f'Healthy-dominant: {healthy_dominant_f}\n'
    stats_text += f'PD-dominant: {pd_dominant_f}\n'
    stats_text += f'Equal: {equal_f}'

    plt.text(0.98, 0.02, stats_text, transform=plt.gca().transAxes,
            fontsize=10, verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(f'{prefix}_families_scatterplot_NO_WEIS.png', dpi=300, bbox_inches='tight')
    print(f"Saved {prefix}_families_scatterplot_NO_WEIS.png")
    plt.close()

def create_interactive_plots(biomarker_data, family_data, prefix):
    """Create interactive plotly scatterplots"""

    # Biomarker plot
    print("\nCreating interactive biomarker scatterplot...")
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    colors = []
    color_names = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])

        if counts['Healthy'] > counts['PD']:
            colors.append('green')
            color_names.append('Healthy-dominant')
        elif counts['PD'] > counts['Healthy']:
            colors.append('red')
            color_names.append('PD-dominant')
        else:
            colors.append('gray')
            color_names.append('Equal')

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=pd_counts,
        y=healthy_counts,
        mode='markers',
        marker=dict(size=10, color=colors, line=dict(width=1, color='black')),
        text=biomarkers,
        customdata=list(zip(biomarkers, healthy_counts, pd_counts, color_names)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Category: %{customdata[3]}<br>' +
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

    healthy_dominant = sum(1 for c in colors if c == 'green')
    pd_dominant = sum(1 for c in colors if c == 'red')
    equal = sum(1 for c in colors if c == 'gray')

    stats_text = f'Total biomarkers: {len(biomarkers)}<br>'
    stats_text += f'Healthy-dominant: {healthy_dominant}<br>'
    stats_text += f'PD-dominant: {pd_dominant}<br>'
    stats_text += f'Equal: {equal}'

    fig.update_layout(
        title=dict(text=f'{prefix} Biomarkers: Healthy vs PD Association (NO WEIS)',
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

    fig.write_html(f'{prefix}_biomarkers_scatterplot_NO_WEIS_interactive.html')
    print(f"Saved {prefix}_biomarkers_scatterplot_NO_WEIS_interactive.html")

    # Family plot
    print("\nCreating interactive family scatterplot...")
    families = []
    family_healthy = []
    family_pd = []
    family_colors = []
    family_color_names = []
    genera_lists = []

    for family, counts in family_data.items():
        families.append(family)
        family_healthy.append(counts['Healthy'])
        family_pd.append(counts['PD'])
        genera_lists.append(', '.join(sorted(counts['genera'])))

        if counts['Healthy'] > counts['PD']:
            family_colors.append('green')
            family_color_names.append('Healthy-dominant')
        elif counts['PD'] > counts['Healthy']:
            family_colors.append('red')
            family_color_names.append('PD-dominant')
        else:
            family_colors.append('gray')
            family_color_names.append('Equal')

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=family_pd,
        y=family_healthy,
        mode='markers',
        marker=dict(size=10, color=family_colors, line=dict(width=1, color='black')),
        text=families,
        customdata=list(zip(families, family_healthy, family_pd, family_color_names, genera_lists)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Category: %{customdata[3]}<br>' +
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

    healthy_dominant_f = sum(1 for c in family_colors if c == 'green')
    pd_dominant_f = sum(1 for c in family_colors if c == 'red')
    equal_f = sum(1 for c in family_colors if c == 'gray')

    stats_text = f'Total families: {len(families)}<br>'
    stats_text += f'Healthy-dominant: {healthy_dominant_f}<br>'
    stats_text += f'PD-dominant: {pd_dominant_f}<br>'
    stats_text += f'Equal: {equal_f}'

    fig.update_layout(
        title=dict(text=f'{prefix} Families: Healthy vs PD Association (NO WEIS)',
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

    fig.write_html(f'{prefix}_families_scatterplot_NO_WEIS_interactive.html')
    print(f"Saved {prefix}_families_scatterplot_NO_WEIS_interactive.html")

# Process 16S data
biomarker_data, family_data = create_scatterplot_data('16S_biomarkers_by_category_taxa_with_family_NO_WEIS.tsv')

print(f"\n16S: {len(biomarker_data)} biomarkers, {len(family_data)} families")

create_static_plots(biomarker_data, family_data, '16S')
create_interactive_plots(biomarker_data, family_data, '16S')

print("\n=== Complete ===")
print("Created 4 plots:")
print("  - 16S_biomarkers_scatterplot_NO_WEIS.png")
print("  - 16S_families_scatterplot_NO_WEIS.png")
print("  - 16S_biomarkers_scatterplot_NO_WEIS_interactive.html")
print("  - 16S_families_scatterplot_NO_WEIS_interactive.html")
