"""
Unified Grading Pipeline - Combines code and theory grading
File: src/agents/unified_grader.py
"""

import asyncio
from pathlib import Path
from typing import Dict
import os
from dotenv import load_dotenv

from src.agents.code_grader import CodeGrader
from src.agents.theory_grader import TheoryGrader

load_dotenv()


class UnifiedGrader:
    """Combines code and theory grading into a single pipeline"""
    
    def __init__(self, gemini_api_key: str, verbose: bool = True):
        self.code_grader = None  # Will be created per submission
        self.theory_grader = TheoryGrader(gemini_api_key, verbose=verbose)
        self.verbose = verbose
    
    async def grade_submission(
        self,
        submission_path: Path,
        questions_config: Dict = None
    ) -> Dict:
        """
        Grade complete submission (code + theory)
        
        Returns:
            {
                "code": {...},
                "theory": {...},
                "final_score": float,
                "grade": str
            }
        """
        
        submission_path = Path(submission_path)
        
        print(f"\n{'='*60}")
        print(f"🎓 Unified Grading Started")
        print(f"{'='*60}\n")
        
        # Grade code
        print("Step 1: Grading Code")
        print("-" * 60)
        self.code_grader = CodeGrader(submission_path, verbose=self.verbose)
        code_results = self.code_grader.grade()
        
        # Grade theory
        print("\nStep 2: Grading Theory")
        print("-" * 60)
        theory_file = submission_path / "theory" / "questions.md"
        
        if theory_file.exists():
            theory_results = await self.theory_grader.grade_all_questions(
                theory_file,
                questions_config or {}
            )
            theory_score = sum(f.score for f in theory_results.values()) / len(theory_results)
        else:
            print("⚠️ No theory/questions.md found - skipping theory grading")
            theory_results = {}
            theory_score = 0.0
        
        # Compute final score
        final_score = (
            code_results["total_score"] * 0.4 +
            theory_score * 0.4 +
            0 * 0.2  # Experiments (not implemented yet)
        )
        
        grade = self._score_to_grade(final_score)
        
        print(f"\n{'='*60}")
        print(f"📊 Grading Complete")
        print(f"{'='*60}")
        print(f"Code:   {code_results['total_score']:.1f}/100")
        print(f"Theory: {theory_score:.1f}/100")
        print(f"Final:  {final_score:.1f}/100 ({grade})")
        print(f"{'='*60}\n")
        
        return {
            "code": code_results,
            "theory": {k: v.dict() for k, v in theory_results.items()},
            "theory_score": theory_score,
            "final_score": final_score,
            "grade": grade,
            "weights": {
                "code": 0.4,
                "theory": 0.4,
                "experiments": 0.2
            }
        }
    
    def generate_combined_feedback(self, results: Dict) -> str:
        """Generate complete feedback report"""
        
        feedback = f"# 🎓 Complete Grading Report\n\n"
        feedback += f"**Final Score: {results['final_score']:.1f}/100 ({results['grade']})**\n\n"
        feedback += "---\n\n"
        
        # Code feedback
        feedback += self.code_grader.generate_feedback()
        feedback += "\n"
        
        # Theory feedback
        feedback += self.theory_grader.generate_report(
            {k: type('obj', (object,), v)() for k, v in results['theory'].items()}
        )
        
        return feedback
    
    def _score_to_grade(self, score: float) -> str:
        """Convert score to grade"""
        if score >= 90:
            return "A"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        else:
            return "F"


async def main():
    """CLI for unified grading"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Grade complete submission")
    parser.add_argument("submission_path", help="Path to submission directory")
    parser.add_argument("--output", help="Output markdown file for feedback")
    
    args = parser.parse_args()
    
    grader = UnifiedGrader(
        gemini_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    results = await grader.grade_submission(Path(args.submission_path))
    
    # Generate feedback
    feedback = grader.generate_combined_feedback(results)
    
    if args.output:
        with open(args.output, 'w') as f:
            f.write(feedback)
        print(f"✅ Feedback saved to {args.output}")
    else:
        print(feedback)


if __name__ == "__main__":
    asyncio.run(main())