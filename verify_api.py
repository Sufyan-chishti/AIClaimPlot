import urllib.request
import urllib.parse
import json

def verify():
    print("[Verification] Starting Flask server API validation tests...")
    
    # 1. Test index page
    try:
        url = "http://127.0.0.1:5000/"
        response = urllib.request.urlopen(url)
        html = response.read().decode('utf-8')
        assert "Claims Processing Hub" in html, "Index page HTML template does not match"
        print("[Verification] Index page (/) loads successfully.")
    except Exception as e:
        print(f"[Verification] FAILED index load: {e}")
        return False

    # 2. Test /api/analyze endpoint
    try:
        url_analyze = "http://127.0.0.1:5000/api/analyze"
        
        # Prepare form data
        data = {
            'name': 'Jane Doe',
            'policy_type': 'Premium Complete',
            'age': '28',
            'years_licensed': '6',
            'vehicle_age': '5',
            'past_claims': '1',
            'policy_limit': '35000',
            'requested_amount': '2400',
            'description': 'I scraped my bumper against a parking lot wall.',
            'sample_name': 'bumper.jpg'
        }
        
        encoded_data = urllib.parse.urlencode(data).encode('utf-8')
        req = urllib.request.Request(url_analyze, data=encoded_data, method='POST')
        
        response = urllib.request.urlopen(req)
        result = json.loads(response.read().decode('utf-8'))
        
        assert 'claim_id' in result, "Claim ID missing in response"
        assert 'original_image_url' in result, "Original image URL missing"
        assert 'gradcam_image_url' in result, "Gradcam image URL missing"
        
        ai = result['ai_results']
        assert 'damage_severity' in ai, "Damage severity missing"
        assert 'fraud_risk' in ai, "Fraud risk missing"
        assert 'xai_tabular' in ai, "Tabular explanations missing"
        
        print("[Verification] API analyze (/api/analyze) successfully returned multimodal predictions and XAI charts:")
        print(f"  - Severity: {ai['damage_severity']} (Confidence: {ai['damage_confidence']:.1f}%)")
        print(f"  - Fraud Risk: {ai['fraud_risk']:.1f}%")
        print(f"  - Urgency: {ai['text_urgency']} (Confidence: {ai['text_confidence']:.1f}%)")
        
        # Keep results for report test
        current_claim_id = result['claim_id']
        current_ai_results = result['ai_results']
        
    except Exception as e:
        print(f"[Verification] FAILED analyze API: {e}")
        return False

    # 3. Test /api/report endpoint (PDF generation)
    try:
        url_report = "http://127.0.0.1:5000/api/report"
        
        payload = {
            'claim_id': current_claim_id,
            'claimant_data': {
                'name': 'Jane Doe',
                'policy_type': 'Premium Complete',
                'age': 28,
                'years_licensed': 6,
                'vehicle_age': 5,
                'past_claims': 1,
                'policy_limit': 35000.0,
                'requested_amount': 2400.0,
                'date': '07/12/2026'
            },
            'accident_description': 'I scraped my bumper against a parking lot wall.',
            'ai_results': current_ai_results,
            'human_adjustments': {
                'severity': 'Minor',
                'payout': 2000.0,
                'decision': 'APPROVED',
                'comments': 'Adjuster verified minor scratch on bumper.'
            }
        }
        
        json_data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            url_report, 
            data=json_data, 
            headers={'Content-Type': 'application/json'}, 
            method='POST'
        )
        
        response = urllib.request.urlopen(req)
        pdf_data = response.read()
        
        # Verify PDF magic number (%PDF-)
        assert pdf_data.startswith(b'%PDF-'), "Response is not a valid PDF file"
        print(f"[Verification] API report (/api/report) successfully generated and returned the PDF binary (Size: {len(pdf_data)} bytes).")
        
    except Exception as e:
        print(f"[Verification] FAILED report API: {e}")
        return False
        
    print("\n[VERIFICATION SUCCESS] The Flask server is running perfectly and all REST endpoints are validated!")
    return True

if __name__ == '__main__':
    verify()
