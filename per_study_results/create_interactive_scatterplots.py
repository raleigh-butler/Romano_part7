#!/usr/bin/env python3
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def create_interactive_scatterplot(file_path, title, output_file):
    """Create interactive scatterplot of biomarkers by Healthy vs PD counts"""

    print(f"\nProcessing {file_path}...")
    df = pd.read_csv(file_path, sep='\t')

    # Dictionary to store counts for each biomarker
    biomarker_data = {}

    # Iterate through columns in groups of 3 (COUNT, Biomarker, FAMILY)
    for i in range(0, len(df.columns), 3):
        if i + 1 >= len(df.columns):
            break

        count_col = df.columns[i]
        biomarker_col = df.columns[i + 1]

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
            count = row[count_col]

            if pd.notna(biomarker) and pd.notna(count):
                if biomarker not in biomarker_data:
                    biomarker_data[biomarker] = {'Healthy': 0, 'PD': 0}

                biomarker_data[biomarker][category_type] += int(count)

    # Convert to lists for plotting
    biomarkers = []
    healthy_counts = []
    pd_counts = []
    colors = []
    color_names = []

    for biomarker, counts in biomarker_data.items():
        biomarkers.append(biomarker.replace('g__', ''))
        healthy_counts.append(counts['Healthy'])
        pd_counts.append(counts['PD'])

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

    print(f"Found {len(biomarkers)} unique biomarkers")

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
        text=biomarkers,
        customdata=list(zip(biomarkers, healthy_counts, pd_counts, color_names)),
        hovertemplate='<b>%{customdata[0]}</b><br>' +
                      'Healthy Count: %{customdata[1]}<br>' +
                      'PD Count: %{customdata[2]}<br>' +
                      'Category: %{customdata[3]}<br>' +
                      '<extra></extra>',
        name='Biomarkers'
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

    stats_text = f'Total biomarkers: {len(biomarkers)}<br>'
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

    return biomarker_data

# Create interactive scatterplots
print("Creating interactive biomarker scatterplots...")

biomarkers_16s = create_interactive_scatterplot(
    '16S_biomarkers_by_category_taxa_with_family.tsv',
    '16S Biomarkers: Healthy vs PD Association',
    '16S_biomarkers_scatterplot_interactive.html'
)

biomarkers_smg = create_interactive_scatterplot(
    'SMG_biomarkers_by_category_taxa_with_family.tsv',
    'SMG Biomarkers: Healthy vs PD Association',
    'SMG_biomarkers_scatterplot_interactive.html'
)

print("\n=== Summary ===")
print(f"16S biomarkers plotted: {len(biomarkers_16s)}")
print(f"SMG biomarkers plotted: {len(biomarkers_smg)}")
print("\nInteractive scatterplots saved:")
print("  - 16S_biomarkers_scatterplot_interactive.html")
print("  - SMG_biomarkers_scatterplot_interactive.html")
print("\nOpen these HTML files in your browser to interact with the plots!")
