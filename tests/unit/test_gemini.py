"""Test Gemini API connection"""
import os
import pytest
from dotenv import load_dotenv

load_dotenv()

def test_gemini_api_key_exists():
    """Test that Gemini API key is configured"""
    api_key = os.getenv("GEMINI_API_KEY")
    assert api_key is not None, "GEMINI_API_KEY not found in .env"
    assert api_key != "your_gemini_api_key_here", "GEMINI_API_KEY not configured"

@pytest.mark.asyncio
async def test_gemini_connection():
    """Test that we can connect to Gemini API"""
    import google.generativeai as genai
    
    api_key = os.getenv("GEMINI_API_KEY")
    genai.configure(api_key=api_key)
    
    model = genai.GenerativeModel('gemini-2.0-flash-exp')
    
    # Simple test prompt
    response = await model.generate_content_async("Say 'hello' if you can read this.")
    
    assert response.text is not None
    assert len(response.text) > 0
    print(f"\n✅ Gemini responded: {response.text[:50]}...")