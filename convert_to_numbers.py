#!/usr/bin/env python3
"""
Convert TSV to Numbers-compatible format
=======================================

Creates a Numbers spreadsheet with the corrected taxonomy data.
Since direct Numbers format creation is complex, we'll create an Excel file
that Numbers can easily import.
"""

import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows

def create_numbers_compatible_file():
    """Create an Excel file that can be imported into Numbers"""

    print("=== CREATING NUMBERS-COMPATIBLE SPREADSHEET ===\n")

    # Load the corrected data
    print("1. Loading corrected taxonomy data...")
    df = pd.read_csv('/Users/raleigh/Desktop/FIG/Romano_part7/smg_16s_top_combo_markers_taxonomy_corrected.tsv', sep='\t')
    print(f"   Loaded {len(df)} biomarkers")

    # Create Excel workbook
    print("2. Creating Excel workbook...")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "SMG_16S_Taxonomy_Corrected"

    # Add data to worksheet
    print("3. Adding data to worksheet...")
    for r in dataframe_to_rows(df, index=False, header=True):
        ws.append(r)

    # Style the header row
    print("4. Formatting header row...")
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center")

    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment

    # Color-code data source
    print("5. Color-coding data sources...")
    smg_fill = PatternFill(start_color="E7F3FF", end_color="E7F3FF", fill_type="solid")  # Light blue
    s16s_fill = PatternFill(start_color="F0F8E7", end_color="F0F8E7", fill_type="solid")  # Light green

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        data_source = row[0].value
        fill = smg_fill if data_source == "SMG" else s16s_fill
        for cell in row:
            cell.fill = fill

    # Auto-adjust column widths
    print("6. Auto-adjusting column widths...")
    for column in ws.columns:
        max_length = 0
        column_letter = column[0].column_letter
        for cell in column:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except:
                pass
        adjusted_width = min(max_length + 2, 50)
        ws.column_dimensions[column_letter].width = adjusted_width

    # Add a summary sheet
    print("7. Creating summary sheet...")
    summary_ws = wb.create_sheet("Summary")

    # Summary statistics
    smg_count = len(df[df['data_source'] == 'SMG'])
    s16s_count = len(df[df['data_source'] == '16S'])
    total_count = len(df)

    summary_data = [
        ["SMG vs 16S Biomarker Taxonomy Summary", ""],
        ["", ""],
        ["Data Source", "Count"],
        ["SMG Biomarkers", smg_count],
        ["16S Biomarkers", s16s_count],
        ["Total Biomarkers", total_count],
        ["", ""],
        ["Corrections Made:", ""],
        ["- g__Firmicutes (SMG)", "Phylum → Kingdom/Phylum"],
        ["- g__Clostridiales (SMG)", "Order → Full taxonomy"],
        ["- g__Intestinimonas (SMG)", "Family corrected"],
        ["- g__Gemmiger (16S)", "Family corrected"],
        ["- g__Scatomorpha (16S)", "Family corrected"],
        ["- g__Limiplasma (16S)", "Family corrected"],
        ["- g__Fusobacterium_A (16S)", "Full taxonomy added"],
        ["- g__Haemophilus_D (16S)", "Full taxonomy added"],
        ["- g__Blautia_A (16S)", "Full taxonomy added"],
        ["- UBA/CAG entries", "Marked as uncertain"]
    ]

    for row_data in summary_data:
        summary_ws.append(row_data)

    # Style summary sheet
    summary_ws['A1'].font = Font(bold=True, size=14)
    summary_ws['A3'].font = Font(bold=True)
    summary_ws['B3'].font = Font(bold=True)
    summary_ws['A8'].font = Font(bold=True)

    # Save the file
    output_file = '/Users/raleigh/Desktop/FIG/Romano_part7/smg_16s_top_combo_markers_taxonomy_corrected.xlsx'
    wb.save(output_file)

    print(f"\n8. Excel file saved: smg_16s_top_combo_markers_taxonomy_corrected.xlsx")
    print("   This file can be opened directly in Numbers!")

    print(f"\n=== FILE SUMMARY ===")
    print(f"Original Numbers file: smg_16s_top_combo_markers_taxonomy.numbers")
    print(f"Corrected TSV file:    smg_16s_top_combo_markers_taxonomy_corrected.tsv")
    print(f"Corrected Excel file:  smg_16s_top_combo_markers_taxonomy_corrected.xlsx")
    print(f"")
    print(f"The Excel file includes:")
    print(f"- All {total_count} biomarkers with complete taxonomy")
    print(f"- Color-coded by data source (SMG = blue, 16S = green)")
    print(f"- Summary sheet with correction details")
    print(f"- Ready for import into Numbers")

if __name__ == "__main__":
    create_numbers_compatible_file()