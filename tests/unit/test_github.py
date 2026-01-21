"""Test GitHub API connection"""
import os
import pytest
from dotenv import load_dotenv
from github import Github, Auth

load_dotenv()

def test_github_token_exists():
    """Test that GitHub token is configured"""
    token = os.getenv("GITHUB_TOKEN")
    assert token is not None, "GITHUB_TOKEN not found in .env"
    assert token != "your_github_personal_access_token_here", "GITHUB_TOKEN not configured"

def test_github_connection():
    """Test that we can connect to GitHub"""
    token = os.getenv("GITHUB_TOKEN")
    auth = Auth.Token(token)
    gh = Github(auth=auth)

    user = gh.get_user()
    assert user.login is not None

    rate_limit = gh.get_rate_limit()
    core = rate_limit.resources.core

    print(f"\n✅ Connected as GitHub user: {user.login}")
    print(f"   Remaining API calls: {core.remaining}")