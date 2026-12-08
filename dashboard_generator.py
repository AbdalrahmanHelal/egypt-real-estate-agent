"""
Competitive comparison dashboard rendered as self-contained HTML with inline styles
(Gradio strips <style> blocks, inline CSS survives).
"""
import json
from datetime import datetime
from pathlib import Path

CHARTS_DIR = Path(__file__).parent / "generated_charts"
CHARTS_DIR.mkdir(exist_ok=True)

def generate_dashboard(
    title: str,
    overview_stats: list,
    price_comparison: dict,
    installment_comparison: list,
    save_html: bool = False
) -> str:
    """
    Generates a highly-styled HTML dashboard using INLINE STYLES.
    This guarantees it renders perfectly in Markdown/Gradio Chatbots without <style> blocks being stripped.
    """
    
    dashboard_id = f"dashboard_{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    # Overview Cards HTML
    cards_html = ""
    for stat in overview_stats:
        cards_html += f"""
<div style="background-color: #f9fafb; border-radius: 12px; padding: 16px; flex: 1; min-width: 140px; border: 1px solid #f3f4f6;">
    <div style="font-size: 13px; color: #4b5563; margin-bottom: 8px;">{stat.get('label', '')}</div>
    <div style="font-size: 24px; font-weight: 500; color: #111827; margin-bottom: 4px;">{stat.get('value', '')}</div>
    <div style="font-size: 12px; color: #6b7280;">{stat.get('subtext', '')}</div>
</div>
"""
    
    # Bar Chart HTML
    bars_html = ""
    max_val = price_comparison.get("max_value", 1)
    for row in price_comparison.get("rows", []):
        pct_width = min((row.get("price", 0) / max_val) * 100, 100)
        
        # Badge
        badge_html = ""
        if row.get("is_target"):
            badge_html = f'<span style="font-size: 11px; padding: 2px 6px; border-radius: 12px; font-weight: 500; background-color: #e0f2fe; color: #0284c7;">you</span>'
        elif row.get("premium"):
            premium = row["premium"]
            if str(premium).startswith("-"):
                badge_html = f'<span style="font-size: 11px; padding: 2px 6px; border-radius: 12px; font-weight: 500; background-color: #dcfce7; color: #16a34a;">{premium}</span>'
            else:
                badge_html = f'<span style="font-size: 11px; padding: 2px 6px; border-radius: 12px; font-weight: 500; background-color: #fee2e2; color: #dc2626;">{premium}</span>'
        
        # Fill color
        fill_color = "#3b82f6" # default target blue
        if not row.get("is_target"):
            fill_color = "#f87171" if row.get("is_higher") else "#86efac"
        
        text_color = "#166534" if fill_color == "#86efac" else "white"
            
        bars_html += f"""
<div style="display: flex; align-items: center; margin-bottom: 16px;">
    <div style="width: 140px; font-size: 14px; font-weight: 500; color: #111827; display: flex; align-items: center; gap: 8px;">
        {row.get("developer", "")} {badge_html}
    </div>
    <div style="flex: 1; background-color: #f3f4f6; height: 24px; border-radius: 4px; position: relative; overflow: hidden; display: flex; align-items: center;">
        <div style="height: 100%; border-radius: 4px; display: flex; align-items: center; justify-content: flex-end; padding-right: 8px; color: {text_color}; font-size: 12px; font-weight: 500; min-width: 40px; background-color: {fill_color}; width: {pct_width}%;">
            {row.get('display_price', str(row.get('price')))}
        </div>
    </div>
</div>
"""
        
    # Table HTML
    table_rows = ""
    for row in installment_comparison:
        is_target = row.get("is_target", False)
        dev_style = "font-weight: 500; color: #2563eb;" if is_target else "font-weight: 500;"
        
        badges = row.get("badges", {})
        badge_style = "background-color: #dcfce7; color: #166534; font-size: 11px; padding: 2px 8px; border-radius: 12px; margin-left: 8px; font-weight: 500;"
        med_badge = f'<span style="{badge_style}">{badges["median_years"]}</span>' if "median_years" in badges else ""
        month_badge = f'<span style="{badge_style}">{badges["monthly"]}</span>' if "monthly" in badges else ""
        
        td_style = "font-size: 14px; color: #111827; padding: 16px 0; border-bottom: 1px solid #f3f4f6;"
        
        table_rows += f"""
<tr>
    <td style="{td_style} text-align: left;"><span style="{dev_style}">{row.get("developer", "")}</span></td>
    <td style="{td_style}">{row.get("median_years", "")} {med_badge}</td>
    <td style="{td_style}">{row.get("max_years", "")}</td>
    <td style="{td_style}">{row.get("monthly", "")} {month_badge}</td>
</tr>
"""
    
    # Assemble complete HTML
    html = f"""
<div id="{dashboard_id}" style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; color: #1f2937; max-width: 850px; margin: 0 auto; background-color: #ffffff; border-radius: 12px; padding: 20px;">
    
    <div style="font-size: 13px; font-weight: 600; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 16px; margin-top: 24px;">{title}</div>
    <div style="display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 32px;">
        {cards_html}
    </div>
    
    <div style="border: 1px solid #e5e7eb; border-radius: 12px; padding: 24px; background-color: #ffffff; margin-bottom: 32px;">
        <div style="font-size: 13px; font-weight: 600; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 16px; margin-top: 0;">PRICE/M² COMPARISON</div>
        <div style="font-size: 12px; color: #6b7280; margin-bottom: 20px;">Max bar = {price_comparison.get('unit_label', '')}</div>
        
        {bars_html}
    </div>
    
    <div style="border: 1px solid #e5e7eb; border-radius: 12px; padding: 24px; background-color: #ffffff; overflow-x: auto;">
        <div style="font-size: 13px; font-weight: 600; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 16px; margin-top: 0;">INSTALLMENT PLAN COMPARISON</div>
        <table style="width: 100%; border-collapse: collapse; text-align: right;">
            <thead>
                <tr>
                    <th style="font-size: 13px; font-weight: 500; color: #4b5563; padding-bottom: 12px; border-bottom: 1px solid #e5e7eb; text-align: left;">Developer</th>
                    <th style="font-size: 13px; font-weight: 500; color: #4b5563; padding-bottom: 12px; border-bottom: 1px solid #e5e7eb;">Median years</th>
                    <th style="font-size: 13px; font-weight: 500; color: #4b5563; padding-bottom: 12px; border-bottom: 1px solid #e5e7eb;">Max years</th>
                    <th style="font-size: 13px; font-weight: 500; color: #4b5563; padding-bottom: 12px; border-bottom: 1px solid #e5e7eb;">Monthly (EGP)</th>
                </tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
    </div>
</div>
"""
    
    if save_html:
        filepath = CHARTS_DIR / f"{dashboard_id}.html"
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)
            
    return html, dashboard_id

if __name__ == "__main__":
    # Test generation
    test_html = generate_dashboard(
        title="OVERVIEW — ROSETTA COAST GROUP (synthetic data)",
        overview_stats=[
            {"label": "Listings", "value": "232", "subtext": "Across 4 areas"},
            {"label": "Median price/m²", "value": "111K", "subtext": "EGP"},
            {"label": "Market premium", "value": "+12.8%", "subtext": "vs market median 98.6K"},
            {"label": "Installment plan", "value": "8 yrs", "subtext": "Median (market: 8 yrs)"},
            {"label": "Top unit type", "value": "Chalet", "subtext": "38% of listings"}
        ],
        price_comparison={
            "max_value": 140000,
            "unit_label": "140K EGP/m²",
            "rows": [
                {"developer": "Rosetta Coast Group", "price": 111000, "display_price": "111K", "is_target": True},
                {"developer": "Golden Ibis Properties", "price": 130700, "display_price": "130.7K", "premium": "+17.6%", "is_higher": True},
                {"developer": "Zamalek Square Partners", "price": 124700, "display_price": "124.7K", "premium": "+12.1%", "is_higher": True},
                {"developer": "Red Sea Horizon", "price": 118700, "display_price": "118.7K", "premium": "+6.7%", "is_higher": True},
                {"developer": "Saqqara Heights", "price": 92800, "display_price": "92.8K", "premium": "-16.6%", "is_higher": False},
                {"developer": "Karnak Urban", "price": 77900, "display_price": "77.9K", "premium": "-29.9%", "is_higher": False},
            ]
        },
        installment_comparison=[
            {"developer": "Rosetta Coast Group", "median_years": 8, "max_years": 10, "monthly": "145K", "is_target": True},
            {"developer": "Karnak Urban", "median_years": 12, "max_years": 12, "monthly": "75K", "badges": {"median_years": "best", "monthly": "lowest"}},
        ],
        save_html=True
    )
    print("Test dashboard generated successfully.")
