# test_features.py
"""
Independent test scripts for each feature
Run these to verify each component works without running the full pipeline
"""
import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    """Test 1: API health check"""
    print("\n" + "="*60)
    print("TEST 1: Health Check")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    print("✅ PASSED")

def test_semantic_clustering():
    """Test 2: Semantic clustering feature"""
    print("\n" + "="*60)
    print("TEST 2: Semantic Clustering")
    print("="*60)
    
    # Test with many classes (should trigger clustering)
    classes = [
        "agricultural", "airplane", "baseballdiamond", "beach", "buildings",
        "chaparral", "denseresidential", "forest", "freeway", "golfcourse",
        "harbor", "intersection", "mediumresidential", "mobilehomepark",
        "overpass", "parkinglot", "river", "runway", "sparseresidential",
        "storagetanks", "tenniscourt"
    ]
    
    response = requests.post(
        f"{BASE_URL}/api/test/clustering",
        json={"classes": classes, "mock_mode": True}
    )
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Clustering needed: {result['clustering_needed']}")
    print(f"Original classes: {result['original_count']}")
    print(f"Meta-classes: {result['meta_class_count']}")
    print(f"\nMeta-class structure:")
    print(json.dumps(result['meta_classes'], indent=2))
    assert response.status_code == 200
    assert result['clustering_needed'] == True
    print("✅ PASSED")
    
    # Test with few classes (should NOT trigger clustering)
    print("\n--- Testing with few classes ---")
    few_classes = ["buildings", "no_buildings"]
    response = requests.post(
        f"{BASE_URL}/api/test/clustering",
        json={"classes": few_classes, "mock_mode": True}
    )
    result = response.json()
    print(f"Clustering needed: {result['clustering_needed']}")
    assert result['clustering_needed'] == False
    print("✅ PASSED")

def test_anomaly_detection():
    """Test 3: Anomaly detection feature"""
    print("\n" + "="*60)
    print("TEST 3: Anomaly Detection")
    print("="*60)
    
    # Test with normal description
    print("--- Testing normal description ---")
    response = requests.post(
        f"{BASE_URL}/api/test/anomaly-detection",
        json={
            "description": "A residential area with houses and streets",
            "expected_classification": "residential",
            "mock_mode": True
        }
    )
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Anomalies detected: {result['anomalies_detected']}")
    print(f"Anomaly list: {result['anomaly_list']}")
    print(f"Confidence: {result['confidence']}")
    assert response.status_code == 200
    print("✅ PASSED")
    
    # Test with anomalous description
    print("\n--- Testing anomalous description ---")
    response = requests.post(
        f"{BASE_URL}/api/test/anomaly-detection",
        json={
            "description": "A residential area with new construction and military vehicles",
            "expected_classification": "residential",
            "geo_context": {"lat": 35.5, "lon": -120.3, "zone": "Zone_A"},
            "mock_mode": True
        }
    )
    
    result = response.json()
    print(f"Anomalies detected: {result['anomalies_detected']}")
    print(f"Anomaly list: {result['anomaly_list']}")
    print(f"Explanation: {result['explanation']}")
    assert result['anomalies_detected'] == True
    print("✅ PASSED")

def test_baseline_synthesis():
    """Test 4: Historical baseline synthesis"""
    print("\n" + "="*60)
    print("TEST 4: Historical Baseline Synthesis")
    print("="*60)
    
    # First, create some mock historical data
    print("--- Creating mock historical data ---")
    for i in range(3):
        response = requests.post(
            f"{BASE_URL}/api/analyze",
            json={
                "image_path": f"/mock/images/test_location_{i}.tif",
                "location_id": "TEST_LOC_001",
                "classes": ["residential", "commercial", "industrial"],
                "geo_context": {"lat": 35.5, "lon": -120.3, "zone": "Test_Zone"},
                "temporal_context": f"2024-01-{15+i}",
                "mock_mode": True
            }
        )
        print(f"  Created record {i+1}: {response.status_code}")
    
    # Now test baseline synthesis
    print("\n--- Testing baseline synthesis ---")
    response = requests.post(
        f"{BASE_URL}/api/test/baseline-synthesis",
        json={
            "location_id": "TEST_LOC_001",
            "limit": 5,
            "mock_mode": True
        }
    )
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Records found: {result['records_found']}")
    print(f"\nBaseline summary:")
    print(result['baseline_summary'])
    assert response.status_code == 200
    assert result['records_found'] > 0
    print("✅ PASSED")

def test_full_analysis():
    """Test 5: Full analysis workflow"""
    print("\n" + "="*60)
    print("TEST 5: Full Analysis Workflow (Mock Mode)")
    print("="*60)
    
    response = requests.post(
        f"{BASE_URL}/api/analyze",
        json={
            "image_path": "/mock/images/surveillance_area_001.tif",
            "location_id": "SURV_AREA_001",
            "classes": [
                "agricultural", "residential", "commercial", "industrial",
                "forest", "water", "infrastructure", "military_installation"
            ],
            "geo_context": {
                "lat": 35.123,
                "lon": -118.456,
                "zone": "Defense_Zone_Alpha"
            },
            "temporal_context": "2024-10-15T14:30:00",
            "mock_mode": True
        }
    )
    
    print(f"Status: {response.status_code}")
    result = response.json()
    
    if result['success']:
        data = result['data']
        print(f"\n📊 ANALYSIS RESULTS:")
        print(f"Status: {data['status']}")
        print(f"Alert Level: {data['alert_level']}")
        print(f"\nClassification:")
        print(f"  Label: {data['classification']['label']}")
        print(f"  Confidence: {data['classification']['confidence']:.2f}")
        print(f"  Meta-class: {data['classification'].get('meta_class', 'N/A')}")
        print(f"\nDescription:")
        print(f"  {data['description']}")
        print(f"\nAnomalies:")
        print(f"  Detected: {data['anomalies']['detected']}")
        if data['anomalies']['detected']:
            print(f"  List: {data['anomalies']['list']}")
        print(f"\n📈 Analysis Report:")
        print(f"{data['analysis']['comparative_report'][:200]}...")
        print(f"\n🚩 Flags:")
        print(f"  Manual Review Required: {data['flags']['requires_manual_review']}")
        print(f"  Used CLIP Fallback: {data['flags']['used_clip_fallback']}")
        print(f"  Low Confidence: {data['flags']['low_confidence']}")
        
        assert response.status_code == 200
        print("\n✅ PASSED")
    else:
        print(f"❌ FAILED: {result['error']}")

def test_history_retrieval():
    """Test 6: History retrieval"""
    print("\n" + "="*60)
    print("TEST 6: History Retrieval")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/api/history/SURV_AREA_001")
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Location: {result['location_id']}")
    print(f"Total records: {result['total_count']}")
    
    if result['total_count'] > 0:
        print(f"\nRecent records:")
        for i, record in enumerate(result['records'][:3], 1):
            print(f"\n  Record {i}:")
            print(f"    Timestamp: {record['timestamp']}")
            print(f"    Classification: {record['classification']}")
            print(f"    Alert Level: {record['alert_level']}")
            print(f"    Confidence: {record.get('confidence', 'N/A')}")
    
    assert response.status_code == 200
    print("\n✅ PASSED")

def test_all_locations():
    """Test 7: Get all monitored locations"""
    print("\n" + "="*60)
    print("TEST 7: All Monitored Locations")
    print("="*60)
    
    response = requests.get(f"{BASE_URL}/api/locations")
    
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Total locations: {result['total']}")
    
    if result['total'] > 0:
        print(f"\nMonitored Locations:")
        for i, loc in enumerate(result['locations'][:5], 1):
            print(f"\n  {i}. {loc['location_id']}")
            print(f"     Last updated: {loc['last_updated']}")
            print(f"     Last classification: {loc['last_classification']}")
            print(f"     Alert level: {loc['alert_level']}")
    
    assert response.status_code == 200
    print("\n✅ PASSED")

def run_all_tests():
    """Run all feature tests in sequence"""
    print("\n" + "="*60)
    print("SURVEILLANCE AGENT - FEATURE TEST SUITE")
    print("="*60)
    
    tests = [
        test_health,
        test_semantic_clustering,
        test_anomaly_detection,
        test_baseline_synthesis,
        test_full_analysis,
        test_history_retrieval,
        test_all_locations
    ]
    
    passed = 0
    failed = 0
    
    for test_func in tests:
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"\n❌ FAILED: {str(e)}")
            failed += 1
    
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"Passed: {passed}/{len(tests)}")
    print(f"Failed: {failed}/{len(tests)}")
    print("="*60 + "\n")
    
    if failed == 0:
        print("✅ All tests passed!")
    else:
        print(f"⚠️  {failed} test(s) failed")

if __name__ == "__main__":
    import time
    
    print("\nWaiting 2 seconds for server to be ready...")
    time.sleep(2)
    
    run_all_tests()