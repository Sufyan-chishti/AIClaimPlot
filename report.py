import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def generate_pdf_report(
    output_path, 
    claim_id, 
    claimant_data, 
    accident_description, 
    ai_results, 
    human_adjustments, 
    gradcam_image_path
):
    """
    Generates a professional PDF claim assessment report.
    """
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )
    
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=15
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=12,
        spaceAfter=8,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['BodyText'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155')
    )
    
    label_style = ParagraphStyle(
        'LabelText',
        parent=styles['BodyText'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#475569')
    )

    badge_red = ParagraphStyle(
        'BadgeRed',
        parent=styles['BodyText'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#DC2626')
    )
    
    badge_green = ParagraphStyle(
        'BadgeGreen',
        parent=styles['BodyText'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#16A34A')
    )
    
    story = []
    
    # Header Title
    story.append(Paragraph("Car Insurance Claim Co-Pilot", title_style))
    story.append(Paragraph(f"<b>Assessment & Audit Report</b> | Claim ID: #{claim_id}", body_style))
    story.append(Spacer(1, 15))
    
    # Divider line
    d_table = Table([[""]], colWidths=[530], rowHeights=[2])
    d_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(d_table)
    story.append(Spacer(1, 15))
    
    # Section 1: Claimant Details
    story.append(Paragraph("1. Claimant & Policy Information", section_heading))
    
    details_data = [
        [
            Paragraph("Claimant Name:", label_style), 
            Paragraph(claimant_data.get('name', 'N/A'), body_style),
            Paragraph("Policy Type:", label_style), 
            Paragraph(claimant_data.get('policy_type', 'N/A'), body_style)
        ],
        [
            Paragraph("Age / Licensed Years:", label_style), 
            Paragraph(f"{claimant_data.get('age', 'N/A')} yrs / {claimant_data.get('years_licensed', 'N/A')} yrs", body_style),
            Paragraph("Vehicle Age:", label_style), 
            Paragraph(f"{claimant_data.get('vehicle_age', 'N/A')} yrs", body_style)
        ],
        [
            Paragraph("Past Claims Count:", label_style), 
            Paragraph(str(claimant_data.get('past_claims', 0)), body_style),
            Paragraph("Policy Limit:", label_style), 
            Paragraph(f"${claimant_data.get('policy_limit', 0):,}", body_style)
        ],
        [
            Paragraph("Requested Payout:", label_style), 
            Paragraph(f"<b>${claimant_data.get('requested_amount', 0):,}</b>", body_style),
            Paragraph("Claim Date:", label_style), 
            Paragraph(claimant_data.get('date', 'N/A'), body_style)
        ]
    ]
    
    t_details = Table(details_data, colWidths=[130, 135, 130, 135])
    t_details.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#F1F5F9')),
    ]))
    story.append(t_details)
    story.append(Spacer(1, 15))
    
    # Accident Description
    story.append(Paragraph("Accident Description (Adjuster Statement)", label_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(f"\"{accident_description}\"", body_style))
    story.append(Spacer(1, 15))
    
    # Section 2: AI Diagnosis and Explainability
    story.append(Paragraph("2. Multimodal AI Diagnostics & Explainability", section_heading))
    
    # AI Predictions Sub-table
    fraud_risk = ai_results.get('fraud_risk', 0)
    fraud_badge = Paragraph(f"{fraud_risk:.1f}% Risk (High Flags)", badge_red) if fraud_risk > 50 else Paragraph(f"{fraud_risk:.1f}% Risk (Low)", badge_green)
    
    ai_predictions_data = [
        [Paragraph("AI Sub-System", label_style), Paragraph("Input Modality", label_style), Paragraph("Prediction Result", label_style), Paragraph("Confidence", label_style)],
        [Paragraph("Damage CNN", body_style), Paragraph("Image File", body_style), Paragraph(ai_results.get('damage_severity', 'N/A'), body_style), Paragraph(f"{ai_results.get('damage_confidence', 0):.1f}%", body_style)],
        [Paragraph("Fraud ANN", body_style), Paragraph("Tabular Profile", body_style), fraud_badge, Paragraph("94.2%", body_style)],
        [Paragraph("NLP Classifier", body_style), Paragraph("Text Notes", body_style), Paragraph(ai_results.get('text_urgency', 'N/A'), body_style), Paragraph(f"{ai_results.get('text_confidence', 0):.1f}%", body_style)],
    ]
    t_ai = Table(ai_predictions_data, colWidths=[120, 120, 180, 110])
    t_ai.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F8FAFC')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('LINEBELOW', (0,0), (-1,0), 1.5, colors.HexColor('#CBD5E1')),
    ]))
    story.append(t_ai)
    story.append(Spacer(1, 15))
    
    # Embedded Images block (Damage + Grad-CAM Heatmap Side-by-side or combined)
    visual_blocks = []
    
    # Let's check if Grad-CAM image exists and append it
    if gradcam_image_path and os.path.exists(gradcam_image_path):
        try:
            # Scale image to fit well on page
            img_w, img_h = 240, 240
            cam_img = Image(gradcam_image_path, width=img_w, height=img_h)
            
            # Create a table to show the Grad-CAM image and XAI features list
            xai_features = ai_results.get('xai_tabular', [])
            xai_text = "<b>Tabular Feature Contributions:</b><br/>"
            for item in xai_features[:5]:
                xai_text += f"• {item['feature']}: {item['importance']}% contribution<br/>"
                
            xai_p = Paragraph(xai_text, body_style)
            
            # Table layout
            xai_layout_data = [
                [cam_img, xai_p]
            ]
            t_xai = Table(xai_layout_data, colWidths=[260, 270])
            t_xai.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('LEFTPADDING', (1,0), (1,0), 15),
            ]))
            visual_blocks.append(Paragraph("<b>Visual AI Overlay (Grad-CAM Heatmap) & Key Factors</b>", label_style))
            visual_blocks.append(Spacer(1, 5))
            visual_blocks.append(t_xai)
        except Exception as e:
            visual_blocks.append(Paragraph(f"<i>Error loading Grad-CAM visualization: {str(e)}</i>", body_style))
            
    if visual_blocks:
        story.append(KeepTogether(visual_blocks))
        story.append(Spacer(1, 15))
        
    # Section 3: Human-in-the-Loop Overrides & Decisions
    story.append(Paragraph("3. Human-in-the-Loop Audit & Decisions", section_heading))
    
    hitl_data = [
        [Paragraph("Parameter Reviewed", label_style), Paragraph("AI Recommendation", label_style), Paragraph("Human Adjusted Value", label_style), Paragraph("Audit Status", label_style)],
        [
            Paragraph("Damage Severity", body_style), 
            Paragraph(ai_results.get('damage_severity', 'N/A'), body_style), 
            Paragraph(human_adjustments.get('severity', 'N/A'), body_style),
            Paragraph("Overridden" if ai_results.get('damage_severity') != human_adjustments.get('severity') else "Approved", body_style)
        ],
        [
            Paragraph("Payout Amount", body_style), 
            Paragraph(f"${ai_results.get('suggested_payout', 0):,}", body_style), 
            Paragraph(f"<b>${human_adjustments.get('payout', 0):,}</b>", body_style),
            Paragraph("Modified" if ai_results.get('suggested_payout') != human_adjustments.get('payout') else "Approved", body_style)
        ],
        [
            Paragraph("Claim Verdict", body_style), 
            Paragraph("Review Flagged", body_style) if fraud_risk > 50 else Paragraph("Auto-Approve", body_style), 
            Paragraph(f"<b>{human_adjustments.get('decision', 'N/A')}</b>", badge_green if human_adjustments.get('decision') == 'APPROVED' else badge_red),
            Paragraph("Finalized", body_style)
        ],
    ]
    
    t_hitl = Table(hitl_data, colWidths=[140, 130, 150, 110])
    t_hitl.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F8FAFC')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('LINEBELOW', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('LINEBELOW', (0,0), (-1,0), 1.5, colors.HexColor('#CBD5E1')),
    ]))
    story.append(t_hitl)
    story.append(Spacer(1, 15))
    
    # Adjuster Comments & Sign-off
    story.append(Paragraph("Reviewer Comments & Rationale", label_style))
    story.append(Spacer(1, 4))
    story.append(Paragraph(human_adjustments.get('comments', 'No comments provided.'), body_style))
    story.append(Spacer(1, 30))
    
    # Signatures
    sig_data = [
        [Paragraph("________________________________________", body_style), Paragraph("____________________", body_style)],
        [Paragraph("<b>Authorized Claims Adjuster Signature</b>", body_style), Paragraph("<b>Audit Date</b>", body_style)]
    ]
    t_sig = Table(sig_data, colWidths=[350, 180])
    t_sig.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_sig)
    
    # Build Document
    doc.build(story)
    print(f"[Report] Claim PDF report generated successfully at: {output_path}")
