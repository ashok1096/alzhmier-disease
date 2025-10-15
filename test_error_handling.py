#!/usr/bin/env python3
"""
Test script to verify error handling for invalid images
"""
import requests
import json
import io

def test_invalid_image():
    """Test with invalid image data"""
    try:
        # Create invalid image data
        invalid_data = b"This is not an image file"
        
        # Test prediction with invalid data
        files = {'file': ('invalid.txt', io.BytesIO(invalid_data), 'text/plain')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files)
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        
        return response.status_code == 400  # Should return bad request
    except Exception as e:
        print(f"❌ Error handling test failed: {e}")
        return False

def test_empty_file():
    """Test with empty file"""
    try:
        # Create empty file
        empty_data = b""
        
        # Test prediction with empty data
        files = {'file': ('empty.jpg', io.BytesIO(empty_data), 'image/jpeg')}
        response = requests.post("http://127.0.0.1:8080/predict", files=files)
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        
        return response.status_code == 400  # Should return bad request
    except Exception as e:
        print(f"❌ Empty file test failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing Error Handling\n")
    
    print("1. Testing invalid image data...")
    test_invalid_image()
    
    print("\n2. Testing empty file...")
    test_empty_file()
    
    print("\n✅ Error handling tests completed!")
