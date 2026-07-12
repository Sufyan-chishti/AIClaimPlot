import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def create_presentation_pdf(output_path):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=54,
        leftMargin=54,
        topMargin=54,
        bottomMargin=54
    )
    
    styles = getSampleStyleSheet()
    
    # Theme colors
    primary_color = colors.HexColor('#1E293B')   # Slate Dark
    accent_color = colors.HexColor('#4F46E5')    # Indigo
    text_color = colors.HexColor('#334155')      # Charcoal Text
    
    # Custom styles
    slide_title_style = ParagraphStyle(
        'SlideTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=24,
        leading=28,
        textColor=accent_color,
        spaceAfter=15
    )
    
    bullet_style = ParagraphStyle(
        'SlideBullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=13,
        leading=19,
        textColor=text_color,
        leftIndent=20,
        firstLineIndent=-10,
        spaceAfter=10
    )
    
    body_style = ParagraphStyle(
        'SlideBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=13,
        leading=18,
        textColor=text_color,
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'SlideSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=19,
        textColor=primary_color,
        spaceBefore=10,
        spaceAfter=10
    )

    story = []
    
    # ---------------------------------------------------------
    # SLIDE 1: Title
    # ---------------------------------------------------------
    story.append(Spacer(1, 100))
    title_p = ParagraphStyle(
        'MainTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=36,
        leading=42,
        textColor=primary_color,
        alignment=1, # Center
        spaceAfter=20
    )
    sub_p = ParagraphStyle(
        'MainSub',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=accent_color,
        alignment=1, # Center
        spaceAfter=40
    )
    credit_p = ParagraphStyle(
        'Credits',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#64748B'),
        alignment=1 # Center
    )
    
    story.append(Paragraph("ClaimPilot", title_p))
    story.append(Paragraph("Multimodal AI Car Insurance Co-Pilot", sub_p))
    story.append(Spacer(1, 30))
    story.append(Paragraph("<b>Hackathon Presentation Script</b><br/>Topic: Built an AI Co-Pilot for Industry", credit_p))
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # SLIDE 2: The Problem
    # ---------------------------------------------------------
    story.append(Paragraph("Slide 1: Current Problems (Hum Kya Solve Kar Rahe Hain?)", slide_title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Traditional claims processing is very slow and expensive because:", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("• <b>Manual Review:</b> Adjusters have to manually read text reports and inspect damage photos.", bullet_style))
    story.append(Paragraph("• <b>Slow Speed:</b> Processing a single claim can take days or weeks.", bullet_style))
    story.append(Paragraph("• <b>Fraud Risks:</b> Manual audits often miss clever fraud patterns in client profiles.", bullet_style))
    story.append(Paragraph("• <b>No Audit Trails:</b> Difficult to track why a specific claim was approved or altered.", bullet_style))
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # SLIDE 3: How it Works (Multimodal AI)
    # ---------------------------------------------------------
    story.append(Paragraph("Slide 2: How It Works? (Multimodal Fusion)", slide_title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("ClaimPilot merges three different data modalities into one system using PyTorch:", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("• <b>1. Damage Photo (Images):</b> A CNN (ResNet18) model classifies vehicle damage severity (Minor, Moderate, Severe).", bullet_style))
    story.append(Paragraph("• <b>2. Claimant Profile (Tabular):</b> A neural MLP (Multi-Layer Perceptron) predicts the <b>Fraud Risk Score</b> based on past claims, age, and limits.", bullet_style))
    story.append(Paragraph("• <b>3. Accident Notes (Text):</b> An NLP model parses driver notes to categorize urgency.", bullet_style))
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # SLIDE 4: Explainable AI (XAI)
    # ---------------------------------------------------------
    story.append(Paragraph("Slide 3: Explainable AI (Decision Transparent Kyun Hai?)", slide_title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("AI must be transparent and trustable. Our system explains its decisions in real-time:", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("• <b>Grad-CAM visual overlay:</b> Displays a spatial heatmap on the vehicle photo to highlight exactly where the model detected damage.", bullet_style))
    story.append(Paragraph("• <b>Feature Contributions:</b> Explains the fraud score by displaying which inputs (e.g. past claims, payout amount) had the highest impact.", bullet_style))
    story.append(Paragraph("• <b>Trustworthy Score:</b> Displays prediction confidence percentages for all models.", bullet_style))
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # SLIDE 5: Human-In-The-Loop (HITL)
    # ---------------------------------------------------------
    story.append(Paragraph("Slide 4: Human-in-the-Loop (Insan Control Mein Hai)", slide_title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("AI is the helper, the Human is the boss. The workflow ensures human compliance:", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("• <b>Audit Desk:</b> The adjuster is presented with the AI suggested severity and payout.", bullet_style))
    story.append(Paragraph("• <b>Interactive Overrides:</b> The human adjuster can easily override the severity class, adjust the payout, and add justification notes.", bullet_style))
    story.append(Paragraph("• <b>Instant PDF Export:</b> Creates a downloadable PDF report detailing AI predictions, Grad-CAM maps, and final human overrides for compliance archiving.", bullet_style))
    story.append(PageBreak())
    
    # ---------------------------------------------------------
    # SLIDE 6: Business Value & Commercialization
    # ---------------------------------------------------------
    story.append(Paragraph("Slide 5: Business Value & Pitch (Hum Paise Kaise Banayein?)", slide_title_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Our product is built as a B2B SaaS platform targeting insurance giants:", body_style))
    story.append(Spacer(1, 10))
    story.append(Paragraph("• <b>75% Time Reduction:</b> Shrinks claim processing cycles from days to minutes.", bullet_style))
    story.append(Paragraph("• <b>Saves Millions in Fraud:</b> Flags high-risk fraud payouts before they are dispatched.", bullet_style))
    story.append(Paragraph("• <b>SaaS Subscription model:</b> Charging a flat per-claim fee or standard monthly access licensing fee to insurance companies.", bullet_style))
    
    doc.build(story)
    print(f"[Presentation] Slide script PDF successfully compiled at: {output_path}")

if __name__ == '__main__':
    create_presentation_pdf("claim_pilot_presentation.pdf")
