"""
Script to add generated assignment to database
Usage: python scripts/add_paper.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.database import init_db, get_session, Paper

def add_paper(
    title: str,
    arxiv_id: str,
    pdf_url: str,
    github_url: str,
    difficulty: float,
    topics: list,
    assignment_config: dict
):
    """Add a paper to the database"""
    
    engine = init_db()
    session = get_session(engine)
    
    # Check if paper already exists
    existing = session.query(Paper).filter_by(arxiv_id=arxiv_id).first()
    
    if existing:
        print(f"⚠️  Paper already exists: {existing.title}")
        print(f"   ID: {existing.id}")
        return existing.id
    
    # Create new paper
    paper = Paper(
        title=title,
        arxiv_id=arxiv_id,
        pdf_url=pdf_url,
        github_url=github_url,
        difficulty=difficulty,
        topics=topics,
        assignment_config=assignment_config
    )
    
    session.add(paper)
    session.commit()
    
    paper_id = paper.id
    
    print(f"✅ Paper added to database!")
    print(f"   ID: {paper_id}")
    print(f"   Title: {title}")
    print(f"   GitHub: {github_url}")
    
    session.close()
    return paper_id


if __name__ == "__main__":
    # Example: Add the Attention paper we just generated
    add_paper(
        title="Attention Is All You Need",
        arxiv_id="1706.03762",
        pdf_url="https://arxiv.org/abs/1706.03762",
        github_url="https://github.com/YOUR_USERNAME/assignment-attention-is-all-you-need",  # UPDATE THIS
        difficulty=7.5,
        topics=["attention", "transformers", "nlp", "deep_learning"],
        assignment_config={
            "theory_questions": 5,
            "coding_tasks": 3,
            "experiment_designs": 2,
            "estimated_hours": 20
        }
    )