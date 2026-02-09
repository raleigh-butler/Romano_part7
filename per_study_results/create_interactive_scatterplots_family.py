#!/usr/bin/env python3
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def create_interactive_scatterplot_by_family(file_path, title, output_file):
    """Create interactive scatterplot of families by Healthy vs PD counts"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    # Dictionary to store counts for each family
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

        # Skip Mixed categories for now
        if category_type == 'Mixed':
            continue

        # Process each row in this category
        for idx, row in df.iterrows():
            biomarker = row[biomarker_col]
            family = row[family_col]
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(family) and pd.notna(count):
                # Skip Unknown families
                if family == 'Unknown':
                    continue

                if family not in family_data:
                    family_data[family] = {'Healthy': 0, 'PD': 0, 'genera': set()}

                family_data[family][category_type] += int(count)
                family_data[family]['genera'].add(biomarker.replace('g__', ''))

    # Convert to lists for plotting
    families = []
    healthy_counts = []
    pd_counts = []
    colors = []
    color_names = []
    genera_lists = []

    for family, counts in family_data.items():
        families.append(family)
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])
        genera_lists.append(', '.join(sorted(counts['genera'])))

        # Determine color based on dominance
        if counts['Healthy'] > counts['PD']:
            colors.append('green')
            color_names.append('Healthy-dominant')
        elif counts['PD'] > counts['Healthy']:
            colors.append('red')
            color_names.append('PD-dominant')
        else:
            colors.append('gray')
            color_names.append('Equal')

    print(f"Found {len(families)} unique families (excluding Unknown)")

    # Create interactive plotly figure
    fig = go.Figure()

    # Add scatter plot
    fig.add_trace(go.Scatter(
        x=pd_counts,
        y=healthy_counts,
        mode='markers',
        marker=dict(
            size=10,
            color=colors,
            line=dict(width=1, color='black')
        ),
        text=families,
        customdata=list(zip(families, healthy_counts, pd_counts, color_names, genera_lists)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Category: %{customdata[3]}<br>' +
                      'Genera: %{customdata[4]}<br>' +
                      '<extra></extra>',
        name='Families'
    ))

    # Add diagonal line (y=x)
    max_val = max(max(pd_counts), max(healthy_counts))
    fig.add_trace(go.Scatter(
        x=[0, max_val],
        y=[0, max_val],
        mode='lines',
        line=dict(color='black', width=1, dash='dash'),
        name='Equal counts',
        hoverinfo='skip'
    ))

    # Update layout
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=20, family='Arial, sans-serif', color='black'),
            x=0.5,
            xanchor='center'
        ),
        xaxis_title=dict(
            text='PD-Associated Count',
            font=dict(size=14, family='Arial, sans-serif', color='black')
        ),
        yaxis_title=dict(
            text='Healthy-Associated Count',
            font=dict(size=14, family='Arial, sans-serif', color='black')
        ),
        hovermode='closest',
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255, 255, 255, 0.8)',
            bordercolor='black',
            borderwidth=1
        ),
        width=1000,
        height=900,
        template='plotly_white',
        font=dict(family='Arial, sans-serif', size=12)
    )

    # Add grid
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='lightgray')

    # Add statistics annotation
    healthy_dominant = sum(1 for c in colors if c == 'green')
    pd_dominant = sum(1 for c in colors if c == 'red')
    equal = sum(1 for c in colors if c == 'gray')

    stats_text = f'Total families: {len(families)}<br>'
    stats_text += f'Healthy-dominant: {healthy_dominant}<br>'
    stats_text += f'PD-dominant: {pd_dominant}<br>'
    stats_text += f'Equal: {equal}'

    fig.add_annotation(
        text=stats_text,
        xref='paper', yref='paper',
        x=0.98, y=0.02,
        xanchor='right', yanchor='bottom',
        bgcolor='wheat',
        bordercolor='black',
        borderwidth=1,
        borderpad=10,
        font=dict(size=11, family='Arial, sans-serif'),
        showarrow=False
    )

    # Save as HTML
    fig.write_html(output_file)
    print(f"Saved interactive scatterplot to {output_file}")

    return family_data

# Create interactive scatterplots by family
print("Creating interactive family-level scatterplots...")

families_16s = create_interactive_scatterplot_by_family(
    '16S_biomarkers_by_category_taxa_with_family.tsv',
    '16S Families: Healthy vs PD Association',
    '16S_families_scatterplot_interactive.html'
)

families_smg = create_interactive_scatterplot_by_family(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    'SMG Families: Healthy vs PD Association',
    'SMG_families_scatterplot_interactive.html'
)

print("\n=== Summary ===")
print(f"16S families plotted: {len(families_16s)}")
print(f"SMG families plotted: {len(families_smg)}")
print("\nInteractive family-level scatterplots saved:")
print("  - 16S_families_scatterplot_interactive.html")
print("  - SMG_families_scatterplot_interactive.html")
print("\nOpen these HTML files in your browser to interact with the plots!")
