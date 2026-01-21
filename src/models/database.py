"""
Database models for Research Mentor Platform
File: src/models/database.py
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, 
    DateTime, JSON, ForeignKey, Text
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker

Base = declarative_base()

# ==================== ORM Models ====================

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True)
    github_username = Column(String, unique=True, nullable=False)
    email = Column(String, unique=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # User preferences (stored as JSON)
    profile = Column(JSON, nullable=False, default={})
    
    # Relationships
    submissions = relationship("Submission", back_populates="user")
    chat_history = relationship("ChatMessage", back_populates="user")
    progress = relationship("UserProgress", back_populates="user", uselist=False)


class Paper(Base):
    __tablename__ = "papers"
    
    id = Column(Integer, primary_key=True)
    title = Column(String, nullable=False)
    arxiv_id = Column(String, unique=True)
    pdf_url = Column(String)
    github_url = Column(String)
    
    difficulty = Column(Float)
    topics = Column(JSON, default=[])
    prerequisites = Column(JSON, default=[])
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    assignment_config = Column(JSON, default={})
    
    submissions = relationship("Submission", back_populates="paper")


class Submission(Base):
    __tablename__ = "submissions"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    paper_id = Column(Integer, ForeignKey("papers.id"), nullable=False)
    
    pr_number = Column(Integer)
    pr_url = Column(String)
    commit_sha = Column(String)
    
    attempt_number = Column(Integer, default=1)
    submitted_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String, default="pending")
    
    user = relationship("User", back_populates="submissions")
    paper = relationship("Paper", back_populates="submissions")
    grades = relationship("Grade", back_populates="submissions")


class Grade(Base):
    __tablename__ = "grades"
    
    id = Column(Integer, primary_key=True)
    submission_id = Column(Integer, ForeignKey("submissions.id"), nullable=False)
    
    theory_score = Column(Float)
    code_score = Column(Float)
    experiment_score = Column(Float)
    final_score = Column(Float)
    
    theory_feedback = Column(JSON, default={})
    code_feedback = Column(JSON, default={})
    experiment_feedback = Column(JSON, default={})
    
    strengths = Column(JSON, default=[])
    weaknesses = Column(JSON, default=[])
    suggestions = Column(JSON, default=[])
    
    graded_at = Column(DateTime, default=datetime.utcnow)
    graded_by = Column(String, default="system")
    
    submission = relationship("Submission", back_populates="grades")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    submission_id = Column(Integer, ForeignKey("submissions.id"), nullable=True)
    
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    
    context = Column(JSON, default={})
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    user = relationship("User", back_populates="chat_history")


class UserProgress(Base):
    __tablename__ = "user_progress"
    
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, unique=True)
    
    topic_mastery = Column(JSON, default={})
    
    papers_completed = Column(Integer, default=0)
    current_streak = Column(Integer, default=0)
    longest_streak = Column(Integer, default=0)
    total_score = Column(Float, default=0.0)
    
    last_activity = Column(DateTime, default=datetime.utcnow)
    
    user = relationship("User", back_populates="progress")


# ==================== Database Functions ====================

def init_db(database_url: str = "sqlite:///./data/mentor.db"):
    """Initialize the database and create all tables"""
    from pathlib import Path
    
    # Ensure data directory exists
    Path("data").mkdir(exist_ok=True)
    
    engine = create_engine(database_url, echo=True)
    Base.metadata.create_all(engine)
    
    print("✅ Database initialized successfully!")
    return engine


def get_session(engine):
    """Get a database session"""
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def seed_test_data(engine):
    """Add test data to database"""
    session = get_session(engine)
    
    # Create test user
    test_user = User(
        github_username="test_user",
        email="test@example.com",
        profile={
            "target": "PhD-ready",
            "depth_mode": "deep",
            "math_level": "advanced",
            "primary_tracks": ["Robotics", "Mathematical AI"],
            "interests": ["control_theory", "graph_learning"]
        }
    )
    
    
    # Create user progress
    progress = UserProgress(
        user=test_user,
        topic_mastery={
            "attention_mechanisms": 0.0,
            "transformers": 0.0
        }
    )
    
    # Create test paper
    test_paper = Paper(
        title="Attention Is All You Need",
        arxiv_id="1706.03762",
        pdf_url="https://arxiv.org/abs/1706.03762",
        difficulty=7.0,
        topics=["attention", "transformers", "nlp"],
        prerequisites=[],
        assignment_config={
            "theory_questions": 5,
            "coding_tasks": 3,
            "experiment_designs": 2,
            "estimated_hours": 20
        }
    )
    
    session.add(test_user)
    session.add(progress)
    session.add(test_paper)
    
    try:
        session.commit()
        print("✅ Test data added successfully!")
        print(f"   - User: {test_user.github_username}")
        print(f"   - Paper: {test_paper.title}")
    except Exception as e:
        session.rollback()
        print(f"⚠️  Warning: Test data might already exist ({e})")
    finally:
        session.close()


# ==================== CLI for initialization ====================

if __name__ == "__main__":
    import sys
    
    print("🗄️  Initializing database...")
    
    engine = init_db()
    
    if "--seed" in sys.argv:
        print("\n🌱 Seeding test data...")
        seed_test_data(engine)
    
    print("\n✅ Database setup complete!")
    print("\nTo verify, run:")
    print("  sqlite3 data/mentor.db '.tables'")