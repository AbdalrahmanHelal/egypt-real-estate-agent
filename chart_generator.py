"""
Interactive Chart Generation Engine
====================================
Creates professional, interactive charts using Plotly.
Returns HTML strings for direct embedding in Gradio.

Usage:
  from chart_generator import generate_chart
  html = generate_chart(
      chart_type="bar",
      title="Price Comparison",
      data={"labels": ["Dev A", "Dev B"], "values": [5000, 6000]}
  )
"""

import plotly.graph_objects as go
import plotly.express as px
import json
from pathlib import Path
from datetime import datetime

# Optional: Cache for chart HTML
CHARTS_DIR = Path(__file__).parent / "generated_charts"
CHARTS_DIR.mkdir(exist_ok=True)


def generate_chart(
    chart_type: str,
    title: str,
    data: dict,
    xlabel: str = None,
    ylabel: str = None,
    color_palette: str = "viridis",
    save_html: bool = False
) -> str:
    """
    Generate an interactive chart using Plotly and return as HTML string.
    
    Args:
        chart_type: 'bar' or 'line'
        title: Chart title
        data: Dict with 'labels' (list) and 'values' (list)
               For multi-series: {'labels': [...], 'series': {'name1': [...], 'name2': [...]}}
        xlabel: X-axis label
        ylabel: Y-axis label
        color_palette: Plotly color palette ('viridis', 'plotly', 'bright', etc.)
        save_html: If True, also save HTML to file for reference
    
    Returns:
        HTML string representing the interactive chart
    
    Raises:
        ValueError: If chart_type is unsupported or data format is invalid
    """
    
    if chart_type not in ["bar", "line"]:
        raise ValueError(f"Unsupported chart_type: {chart_type}. Use 'bar' or 'line'.")
    
    if not isinstance(data, dict) or "labels" not in data:
        raise ValueError("data must be a dict with 'labels' key.")
    
    labels = data["labels"]
    fig = None
    
    try:
        if chart_type == "bar":
            # Single series bar chart
            if "values" in data:
                values = data["values"]
                if len(values) != len(labels):
                    raise ValueError("Length of values must match length of labels")
                
                fig = go.Figure(data=[
                    go.Bar(
                        x=labels,
                        y=values,
                        marker=dict(
                            color=values,
                            colorscale=color_palette,
                            showscale=False,
                            line=dict(color='rgba(0,0,0,0.2)', width=1.5)
                        ),
                        text=[f'{v:,.0f}' for v in values],
                        textposition='outside',
                        hovertemplate='<b>%{x}</b><br>Value: %{y:,.0f}<extra></extra>'
                    )
                ])
            
            # Multi-series bar chart
            elif "series" in data:
                series_data = data["series"]
                # Handle single vs multiple series for color selection
                if len(series_data) == 1:
                    colors = ["#636EFA"]  # Use default blue for single series
                else:
                    colors = px.colors.qualitative.Set2 if color_palette == "plotly" else px.colors.sample_colorscale(color_palette, [n/(len(series_data)-1) for n in range(len(series_data))])
                
                fig = go.Figure()
                for idx, (series_name, values) in enumerate(series_data.items()):
                    fig.add_trace(go.Bar(
                        x=labels,
                        y=values,
                        name=series_name,
                        marker=dict(color=colors[idx % len(colors)]),
                        text=[f'{v:,.0f}' for v in values],
                        textposition='outside',
                        hovertemplate=f'<b>{series_name}</b><br>%{{x}}: %{{y:,.0f}}<extra></extra>'
                    ))
            else:
                raise ValueError("data must have 'values' or 'series' key for bar charts")
        
        elif chart_type == "line":
            # Single series line chart
            if "values" in data:
                values = data["values"]
                if len(values) != len(labels):
                    raise ValueError("Length of values must match length of labels")
                
                fig = go.Figure(data=[
                    go.Scatter(
                        x=labels,
                        y=values,
                        mode='lines+markers',
                        name='Values',
                        line=dict(color='#636EFA', width=3),
                        marker=dict(size=8, symbol='circle'),
                        fill='tozeroy',
                        fillcolor='rgba(99, 110, 250, 0.2)',
                        hovertemplate='<b>%{x}</b><br>Value: %{y:,.0f}<extra></extra>'
                    )
                ])
            
            # Multi-series line chart
            elif "series" in data:
                series_data = data["series"]
                # Handle single vs multiple series for color selection
                if len(series_data) == 1:
                    colors = ["#636EFA"]  # Use default blue for single series
                else:
                    colors = px.colors.qualitative.Set1 if color_palette == "plotly" else px.colors.sample_colorscale(color_palette, [n/(len(series_data)-1) for n in range(len(series_data))])
                
                fig = go.Figure()
                for idx, (series_name, values) in enumerate(series_data.items()):
                    fig.add_trace(go.Scatter(
                        x=labels,
                        y=values,
                        mode='lines+markers',
                        name=series_name,
                        line=dict(color=colors[idx % len(colors)], width=2.5),
                        marker=dict(size=7),
                        hovertemplate=f'<b>{series_name}</b><br>%{{x}}: %{{y:,.0f}}<extra></extra>'
                    ))
            else:
                raise ValueError("data must have 'values' or 'series' key for line charts")
        
        # Format figure
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=18, family="Arial, sans-serif", color="#333"),
                x=0.5,
                xanchor='center'
            ),
            xaxis=dict(
                title=xlabel or "Categories",
                showgrid=True,
                gridwidth=1,
                gridcolor='rgba(200,200,200,0.3)',
                zeroline=False,
                title_font=dict(size=12, color="#666")
            ),
            yaxis=dict(
                title=ylabel or "Values",
                showgrid=True,
                gridwidth=1,
                gridcolor='rgba(200,200,200,0.3)',
                zeroline=False,
                title_font=dict(size=12, color="#666")
            ),
            hovermode='closest',
            plot_bgcolor='rgba(250,250,250,0.9)',
            paper_bgcolor='white',
            font=dict(family="Arial, sans-serif", size=11),
            height=500,
            margin=dict(l=70, r=50, t=80, b=80),
            showlegend=True if (chart_type == "line" or ("series" in data)) else False,
            legend=dict(
                x=0.98,
                y=0.98,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='rgba(0,0,0,0.2)',
                borderwidth=1
            )
        )
        
        # Generate HTML
        html = fig.to_html(include_plotlyjs='cdn', div_id=f"chart_{datetime.now().strftime('%Y%m%d%H%M%S')}")
        
        # Optionally save to file
        if save_html:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            filepath = CHARTS_DIR / f"chart_{timestamp}.html"
            with open(filepath, 'w') as f:
                f.write(html)
            print(f"Chart saved to {filepath}")
        
        return html
    
    except Exception as e:
        raise ValueError(f"Failed to generate {chart_type} chart: {str(e)}")


if __name__ == "__main__":
    # Test single-series bar chart
    test_data_bar = {
        "labels": ["Rosetta Coast Group", "Obelisk Homes", "Pharos Living", "Lotus Ridge Developments", "Papyrus Estates"],
        "values": [65000, 72000, 58000, 69000, 75000]
    }
    html = generate_chart(
        chart_type="bar",
        title="Price per m² by Developer",
        data=test_data_bar,
        ylabel="Price (EGP/m²)"
    )
    print(f"✓ Bar chart generated ({len(html)} bytes)")
    
    # Test multi-series bar chart
    test_data_multi_bar = {
        "labels": ["New Capital", "New Cairo", "Ain Sokhna"],
        "series": {
            "Rosetta Coast Group": [65000, 82000, 45000],
            "Obelisk Homes": [72000, 89000, 52000],
            "Pharos Living": [58000, 75000, 40000]
        }
    }
    html = generate_chart(
        chart_type="bar",
        title="Price Comparison Across Developers & Areas",
        data=test_data_multi_bar,
        ylabel="Price (EGP/m²)"
    )
    print(f"✓ Multi-series bar chart generated ({len(html)} bytes)")
    
    # Test line chart
    test_data_line = {
        "labels": ["2023-Q1", "2023-Q2", "2023-Q3", "2023-Q4", "2024-Q1", "2024-Q2"],
        "series": {
            "Rosetta Coast Group": [60000, 62000, 63000, 65000, 67000, 65000],
            "Market Average": [65000, 66000, 67000, 69000, 71000, 72000]
        }
    }
    html = generate_chart(
        chart_type="line",
        title="Price Trend Over Time",
        data=test_data_line,
        ylabel="Price (EGP/m²)"
    )
    print(f"✓ Line chart generated ({len(html)} bytes)")

