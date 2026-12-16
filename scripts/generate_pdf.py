"""Generate the 5-page sample real-estate PDF used as the RAG knowledge base.

All places, properties, agencies and figures are fictional sample data.
Also writes data/qa_pairs.jsonl, the small training set used for LoRA fine-tuning.

Usage:  python scripts/generate_pdf.py
"""
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = ROOT / "data" / "real_estate.pdf"
QA_PATH = ROOT / "data" / "qa_pairs.jsonl"

styles = getSampleStyleSheet()
H1, H2, BODY = styles["Title"], styles["Heading2"], styles["BodyText"]


def table(rows):
    t = Table(rows, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f4858")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f5")]),
    ]))
    return t


def p(text):
    return Paragraph(text, BODY)


PAGES = [
    # ---------------- Page 1 ----------------
    [
        Paragraph("Maplewood Valley Real Estate Report 2026", H1),
        p("<i>Sample document - all places, properties and figures are fictional.</i>"),
        Paragraph("1. Market Overview", H2),
        p("The Maplewood Valley housing market stayed resilient through 2026. The median home sale price "
          "reached <b>$412,000</b>, up <b>5.8%</b> year over year. Homes spent an average of <b>27 days on "
          "market</b>, compared with 34 days in 2025. Active inventory stood at <b>1,240 listings</b>, "
          "representing about <b>2.9 months of supply</b>, which indicates a seller's market."),
        p("The average 30-year fixed mortgage rate in the region was <b>6.1%</b>, while the average 15-year "
          "fixed rate was <b>5.4%</b>. First-time buyers made up <b>31%</b> of all purchases."),
        Spacer(1, 0.3 * cm),
        table([
            ["Metric", "2025", "2026"],
            ["Median sale price", "$389,500", "$412,000"],
            ["Average days on market", "34", "27"],
            ["Closed sales", "4,870", "5,115"],
            ["Months of supply", "3.6", "2.9"],
            ["Average price per sq ft", "$214", "$228"],
        ]),
        Spacer(1, 0.3 * cm),
        p("Analysts at Valley Home Analytics expect price growth to slow to around <b>3%</b> in 2027 as new "
          "construction in the Riverside district adds roughly 600 homes to the market."),
    ],
    # ---------------- Page 2 ----------------
    [
        Paragraph("2. Featured Property Listings", H2),
        p("The following properties are currently listed by Cedar & Stone Realty, the listing agency for "
          "all featured homes in this report."),
        table([
            ["ID", "Address", "Type", "Beds/Baths", "Sq ft", "Price"],
            ["MV-101", "14 Birch Lane, Oak Hill", "Single-family", "4 / 3", "2,450", "$565,000"],
            ["MV-102", "220 Harbor St, Apt 5B, Riverside", "Condo", "2 / 2", "1,100", "$289,000"],
            ["MV-103", "7 Meadow Court, Greenfield", "Townhouse", "3 / 2.5", "1,780", "$374,500"],
            ["MV-104", "89 Summit Road, Oak Hill", "Single-family", "5 / 4", "3,600", "$829,000"],
            ["MV-105", "31 Elm Street, Old Town", "Bungalow", "2 / 1", "980", "$245,000"],
        ]),
        Spacer(1, 0.3 * cm),
        p("<b>MV-101, 14 Birch Lane (price $565,000):</b> renovated kitchen (2024), solar panels, two-car garage and a large "
          "fenced backyard. Walking distance to Oak Hill Elementary. HOA fee: none."),
        p("<b>MV-102, 220 Harbor St (price $289,000):</b> river-view condo on the 5th floor with a gym, rooftop terrace and "
          "one reserved parking space. HOA fee: <b>$320 per month</b>."),
        p("<b>MV-103, 7 Meadow Court (price $374,500):</b> end-unit townhouse with a private patio, built in 2019. "
          "HOA fee: <b>$180 per month</b>, covering landscaping and snow removal."),
        p("<b>MV-104, 89 Summit Road (price $829,000):</b> luxury home with a home office, heated pool and mountain views on a "
          "0.6-acre lot. Property tax last year: $10,360."),
        p("<b>MV-105, 31 Elm Street (price $245,000):</b> 1950s bungalow, ideal starter home or rental; needs a new roof "
          "(estimated cost $12,000). Within 5 minutes of the Old Town train station."),
    ],
    # ---------------- Page 3 ----------------
    [
        Paragraph("3. Neighborhood Guide", H2),
        table([
            ["Neighborhood", "Median price", "Price / sq ft", "School rating", "Commute to downtown"],
            ["Oak Hill", "$598,000", "$262", "9 / 10", "25 min"],
            ["Riverside", "$331,000", "$247", "7 / 10", "10 min"],
            ["Greenfield", "$389,000", "$212", "8 / 10", "30 min"],
            ["Old Town", "$268,000", "$255", "6 / 10", "5 min"],
        ]),
        Spacer(1, 0.3 * cm),
        p("<b>Oak Hill</b> is the most expensive neighborhood and is popular with families because of its "
          "top-rated schools and large lots. <b>Riverside</b> is the fastest-growing area, with new condo "
          "towers, a riverfront park and a planned light-rail stop opening in 2028."),
        p("<b>Greenfield</b> offers the best value per square foot and has a new community center, a "
          "farmers market every Saturday and many newer townhouses. <b>Old Town</b> is the historic "
          "center, with walkable streets, restaurants and the main train station; homes there are older "
          "and often need renovation."),
        p("Crime rates fell in every neighborhood in 2026; Greenfield recorded the lowest rate in the valley."),
    ],
    # ---------------- Page 4 ----------------
    [
        Paragraph("4. Buying Process and Costs", H2),
        p("<b>Step 1 - Pre-approval:</b> obtain a mortgage pre-approval letter before viewing homes. Most "
          "lenders require a credit score of at least <b>620</b> for a conventional loan."),
        p("<b>Step 2 - Down payment:</b> conventional loans require a minimum down payment of <b>5%</b>; "
          "putting down less than <b>20%</b> usually requires private mortgage insurance (PMI), which costs "
          "about 0.5% to 1% of the loan amount per year."),
        p("<b>Step 3 - Offer and earnest money:</b> buyers typically deposit earnest money of <b>1% to 2%</b> "
          "of the purchase price when the offer is accepted."),
        p("<b>Step 4 - Inspection:</b> a standard home inspection costs between <b>$400 and $600</b> and "
          "should be completed within the 10-day inspection contingency period."),
        p("<b>Step 5 - Closing:</b> buyer closing costs in Maplewood Valley average <b>2% to 4%</b> of the "
          "purchase price and include lender fees, title insurance, appraisal (about $550) and recording "
          "fees. The typical time from accepted offer to closing is <b>30 to 45 days</b>."),
        p("Example: on a $400,000 home with 10% down, the buyer needs a $40,000 down payment plus roughly "
          "$8,000 to $16,000 in closing costs."),
    ],
    # ---------------- Page 5 ----------------
    [
        Paragraph("5. Renting, Investment and FAQ", H2),
        p("The average monthly rent for a two-bedroom apartment is <b>$1,850</b>. Average gross rental yields "
          "are <b>6.2%</b> in Old Town, <b>5.4%</b> in Riverside, <b>4.9%</b> in Greenfield and <b>3.8%</b> "
          "in Oak Hill. The rental vacancy rate is <b>4.1%</b>."),
        p("The county property tax rate is <b>1.25%</b> of assessed value per year. Owner-occupied homes "
          "qualify for a homestead exemption that reduces assessed value by <b>$25,000</b>."),
        Paragraph("Frequently Asked Questions", H2),
        p("<b>Q: Can foreigners buy property in Maplewood Valley?</b> A: Yes, there are no restrictions on "
          "foreign buyers, but they usually need a 25% to 30% down payment."),
        p("<b>Q: Are short-term rentals allowed?</b> A: Short-term rentals under 30 days require a city "
          "permit costing $250 per year and are banned in Oak Hill."),
        p("<b>Q: How long does it take to sell a home?</b> A: About 27 days on market on average, plus "
          "30 to 45 days to close."),
        p("<b>Q: Who do I contact?</b> A: Cedar & Stone Realty, open Monday to Saturday, 9 am to 6 pm."),
    ],
]

QA_PAIRS = [
    ("What was the median home sale price in Maplewood Valley in 2026?", "The median home sale price in 2026 was $412,000, up 5.8% year over year. [Page 1]"),
    ("How many days did homes stay on the market on average in 2026?", "Homes spent an average of 27 days on market in 2026, down from 34 days in 2025. [Page 1]"),
    ("What is the average 30-year mortgage rate?", "The average 30-year fixed mortgage rate in the region was 6.1%. [Page 1]"),
    ("How much does the condo at 220 Harbor St cost?", "The condo MV-102 at 220 Harbor St, Apt 5B, Riverside is listed at $289,000 with an HOA fee of $320 per month. [Page 2]"),
    ("Which property has a heated pool?", "MV-104 at 89 Summit Road, Oak Hill has a heated pool; it is listed at $829,000. [Page 2]"),
    ("What is the cheapest featured listing?", "The cheapest featured listing is MV-105, a 2-bed bungalow at 31 Elm Street, Old Town, for $245,000. [Page 2]"),
    ("Which neighborhood has the best school rating?", "Oak Hill has the best school rating at 9 out of 10. [Page 3]"),
    ("What is the commute from Riverside to downtown?", "The commute from Riverside to downtown is about 10 minutes. [Page 3]"),
    ("Which neighborhood has the lowest crime rate?", "Greenfield recorded the lowest crime rate in the valley in 2026. [Page 3]"),
    ("What is the minimum down payment for a conventional loan?", "Conventional loans require a minimum down payment of 5%; below 20% usually requires PMI. [Page 4]"),
    ("How much does a home inspection cost?", "A standard home inspection costs between $400 and $600. [Page 4]"),
    ("What are typical buyer closing costs?", "Buyer closing costs average 2% to 4% of the purchase price. [Page 4]"),
    ("What is the property tax rate?", "The county property tax rate is 1.25% of assessed value per year, with a $25,000 homestead exemption for owner-occupied homes. [Page 5]"),
    ("What is the average rent for a two-bedroom apartment?", "The average monthly rent for a two-bedroom apartment is $1,850. [Page 5]"),
    ("Are short-term rentals allowed in Oak Hill?", "No. Short-term rentals under 30 days need a $250 yearly city permit and are banned in Oak Hill. [Page 5]"),
    ("Which area has the highest rental yield?", "Old Town has the highest gross rental yield at 6.2%. [Page 5]"),
    ("What is the price of Bitcoin today?", "I'm sorry, I can't find that in the provided document."),
    ("Who won the football world cup?", "I'm sorry, I can't find that in the provided document."),
]


def main():
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    story = []
    for i, page in enumerate(PAGES):
        story.extend(page)
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, title="Maplewood Valley Real Estate Report 2026",
                            leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm)
    doc.build(story)
    with QA_PATH.open("w", encoding="utf-8") as f:
        for q, a in QA_PAIRS:
            f.write(json.dumps({"question": q, "answer": a}) + "\n")
    print(f"Wrote {PDF_PATH} and {QA_PATH}")


if __name__ == "__main__":
    main()
