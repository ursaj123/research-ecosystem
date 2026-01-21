"""Test to verify project setup"""

def test_imports():
    """Test that we can import required packages"""
    try:
        import google.generativeai
        import github
        import sqlalchemy
        import streamlit
        import fastapi
        assert True
    except ImportError as e:
        assert False, f"Failed to import: {e}"

def test_config_exists():
    """Test that config file exists"""
    import os
    assert os.path.exists("config.yaml"), "config.yaml not found"
    assert os.path.exists(".env"), ".env not found"

