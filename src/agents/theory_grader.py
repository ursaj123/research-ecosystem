"""
Theory Grading Agent - LLM-based evaluation of theoretical answers
File: src/agents/theory_grader.py

Usage:
    from src.agents.theory_grader import TheoryGrader
    grader = TheoryGrader(gemini_api_key="...")
    feedback = await grader.grade_answer(submission)
"""

import yaml
import json
import re
from typing import Dict, List, Optional
from pathlib import Path
import google.generativeai as genai
from pydantic import BaseModel


# ==================== Data Models ====================

class TheorySubmission(BaseModel):
    """Structured theory submission"""
    question_id: str
    question: str
    answer: str
    expected_concepts: List[str]
    difficulty: float


class TheoryFeedback(BaseModel):
    """Structured feedback for a single answer"""
    score: float  # 0-100
    correctness: float  # 0-1
    rigor: float  # 0-1
    clarity: float  # 0-1
    strengths: List[str]
    weaknesses: List[str]
    missing_concepts: List[str]
    suggestions: str


# ==================== Theory Grader ====================

class TheoryGrader:
    """
    Grades theoretical answers using a multi-stage LLM approach:
    
    Stage 1: Concept Extraction
    Stage 2: Rubric-Based Grading
    Stage 3: Feedback Generation
    """
    
    def __init__(
        self,
        gemini_api_key: str,
        rubric: Optional[Dict] = None,
        verbose: bool = True
    ):
        genai.configure(api_key=gemini_api_key)
        
        self.model = genai.GenerativeModel(
            'gemini-2.0-flash-exp',
            generation_config={
                "temperature": 0.2,  # Low for consistency
                "max_output_tokens": 4000,
            }
        )
        
        self.rubric = rubric or self._default_rubric()
        self.verbose = verbose
    
    def _log(self, message: str):
        """Print log message if verbose"""
        if self.verbose:
            print(message)
    
    def _default_rubric(self) -> Dict:
        """Default grading rubric"""
        return {
            "correctness": {
                "weight": 0.5,
                "description": "Is the core argument correct?"
            },
            "rigor": {
                "weight": 0.3,
                "description": "Mathematical precision and proof quality"
            },
            "clarity": {
                "weight": 0.2,
                "description": "How well is it explained?"
            }
        }
    
    async def extract_concepts(self, answer: str) -> List[str]:
        """
        Stage 1: Extract key concepts mentioned in the answer
        """
        prompt = f"""Analyze this student's answer and extract the key mathematical/technical concepts they mention.

Student Answer:
{answer}

List ONLY the concepts explicitly mentioned or used. Output as a simple JSON array with no other text.

Example: ["gradient descent", "lipschitz continuity", "convergence rate"]

Output:"""

        try:
            response = await self.model.generate_content_async(prompt)
            text = response.text.strip()
            
            # Clean up response
            text = text.replace("```json", "").replace("```", "").strip()
            
            concepts = json.loads(text)
            return concepts
        except:
            return []
    
    async def grade_answer(
        self,
        submission: TheorySubmission,
        reference_solution: Optional[str] = None
    ) -> TheoryFeedback:
        """
        Main grading pipeline
        """
        
        self._log(f"📝 Grading question: {submission.question_id}")
        
        # Stage 1: Extract concepts
        mentioned_concepts = await self.extract_concepts(submission.answer)
        
        self._log(f"   Found concepts: {', '.join(mentioned_concepts[:3])}...")
        
        # Stage 2: Rubric-based grading
        grading_prompt = self._build_grading_prompt(
            submission,
            mentioned_concepts,
            reference_solution
        )
        
        response = await self.model.generate_content_async(grading_prompt)
        
        # Stage 3: Parse feedback
        feedback = self._parse_feedback(
            response.text,
            mentioned_concepts,
            submission.expected_concepts
        )
        
        self._log(f"   Score: {feedback.score:.1f}/100")
        
        return feedback
    
    def _build_grading_prompt(
        self,
        submission: TheorySubmission,
        mentioned_concepts: List[str],
        reference_solution: Optional[str]
    ) -> str:
        """Build the grading prompt with rubric enforcement"""
        
        prompt = f"""You are an expert educator grading a theoretical answer in machine learning/mathematics.

**Question:**
{submission.question}

**Difficulty Level:** {submission.difficulty}/10

**Student's Answer:**
{submission.answer}

**Expected Concepts:**
{', '.join(submission.expected_concepts)}

**Concepts Student Mentioned:**
{', '.join(mentioned_concepts) if mentioned_concepts else 'None identified'}

"""
        
        if reference_solution:
            prompt += f"""**Reference Solution (for comparison):**
{reference_solution}

"""
        
        prompt += """**Grading Criteria:**

1. **Correctness (0-1)**: Is the core argument correct?
   - 1.0: Fully correct, no errors
   - 0.8-0.9: Correct with minor gaps
   - 0.5-0.7: Partially correct, some errors
   - 0.0-0.4: Fundamental errors

2. **Rigor (0-1)**: Mathematical precision
   - 1.0: Rigorous proof with all steps
   - 0.8-0.9: Good reasoning, minor gaps
   - 0.5-0.7: Hand-wavy, missing steps
   - 0.0-0.4: No justification

3. **Clarity (0-1)**: Explanation quality
   - 1.0: Crystal clear, well-organized
   - 0.8-0.9: Clear but could improve
   - 0.5-0.7: Somewhat confusing
   - 0.0-0.4: Very unclear

**CRITICAL: Output ONLY valid JSON with no other text. No markdown, no backticks, no explanations.**

{{
  "correctness": 0.0-1.0,
  "rigor": 0.0-1.0,
  "clarity": 0.0-1.0,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "suggestions": "Specific, actionable advice. Be Socratic - ask guiding questions."
}}

Be honest but constructive. Focus on helping the student improve."""

        return prompt
    
    def _parse_feedback(
        self,
        llm_output: str,
        mentioned_concepts: List[str],
        expected_concepts: List[str]
    ) -> TheoryFeedback:
        """Parse LLM output into structured feedback"""
        
        try:
            # Clean JSON output
            cleaned = llm_output.strip()
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()
            
            # Sometimes LLM adds text before/after JSON
            # Try to extract JSON object
            match = re.search(r'\{.*\}', cleaned, re.DOTALL)
            if match:
                cleaned = match.group(0)
            
            feedback_data = json.loads(cleaned)
            
            # Calculate weighted score
            weights = self.rubric
            score = (
                feedback_data["correctness"] * weights.get("correctness", {}).get("weight", 0.5) +
                feedback_data["rigor"] * weights.get("rigor", {}).get("weight", 0.3) +
                feedback_data["clarity"] * weights.get("clarity", {}).get("weight", 0.2)
            ) * 100
            
            # Find missing concepts
            missing = list(set(expected_concepts) - set(mentioned_concepts))
            
            return TheoryFeedback(
                score=score,
                correctness=feedback_data["correctness"],
                rigor=feedback_data["rigor"],
                clarity=feedback_data["clarity"],
                strengths=feedback_data.get("strengths", []),
                weaknesses=feedback_data.get("weaknesses", []),
                missing_concepts=missing,
                suggestions=feedback_data.get("suggestions", "")
            )
            
        except Exception as e:
            # Fallback if parsing fails
            self._log(f"   ⚠️ Failed to parse LLM output: {e}")
            
            return TheoryFeedback(
                score=0.0,
                correctness=0.0,
                rigor=0.0,
                clarity=0.0,
                strengths=[],
                weaknesses=[f"Grading error: {str(e)}"],
                missing_concepts=expected_concepts,
                suggestions="Please resubmit - grading failed."
            )
    
    async def grade_all_questions(
        self,
        submission_file: Path,
        questions_config: Dict
    ) -> Dict[str, TheoryFeedback]:
        """Grade all theory questions in a submission file"""
        
        self._log(f"\n{'='*60}")
        self._log(f"📚 Theory Grading Started")
        self._log(f"{'='*60}\n")
        
        # Load student's markdown answers
        with open(submission_file) as f:
            content = f.read()
        
        # Parse answers
        answers = self._parse_markdown_answers(content)
        
        self._log(f"Found {len(answers)} answers to grade\n")
        
        results = {}
        
        for q_id, answer_text in answers.items():
            question_spec = questions_config.get(q_id, {})
            
            submission = TheorySubmission(
                question_id=q_id,
                question=question_spec.get("question", ""),
                answer=answer_text,
                expected_concepts=question_spec.get("expected_concepts", []),
                difficulty=question_spec.get("difficulty", 5.0)
            )
            
            feedback = await self.grade_answer(submission)
            results[q_id] = feedback
        
        # Calculate average
        avg_score = sum(f.score for f in results.values()) / len(results) if results else 0
        
        self._log(f"\n{'='*60}")
        self._log(f"📊 Theory Grading Complete")
        self._log(f"{'='*60}")
        self._log(f"Average Score: {avg_score:.1f}/100")
        self._log(f"{'='*60}\n")
        
        return results
    
    def _parse_markdown_answers(self, content: str) -> Dict[str, str]:
        """
        Parse markdown file to extract answers
        
        Expected format:
        ## Question Q1
        ...
        **Your Answer:**
        [answer content]
        ---
        """
        answers = {}
        lines = content.split('\n')
        
        current_q = None
        capturing = False
        answer_lines = []
        
        for line in lines:
            # Detect question headers
            if line.startswith('## Question'):
                # Save previous answer
                if current_q and answer_lines:
                    answers[current_q] = '\n'.join(answer_lines).strip()
                    answer_lines = []
                
                # Extract question ID (e.g., "Q1" from "## Question Q1")
                match = re.search(r'Question\s+(\w+)', line)
                if match:
                    current_q = match.group(1).lower()
                capturing = False
            
            # Start capturing after "Your Answer:"
            elif '**Your Answer:**' in line or 'Your Answer:' in line:
                capturing = True
            
            # Stop at separator
            elif line.strip() == '---':
                if current_q and answer_lines:
                    answers[current_q] = '\n'.join(answer_lines).strip()
                    answer_lines = []
                capturing = False
            
            # Capture answer content
            elif capturing and line.strip():
                # Skip placeholder text
                if '[Write your answer here' not in line:
                    answer_lines.append(line)
        
        # Capture last answer
        if current_q and answer_lines:
            answers[current_q] = '\n'.join(answer_lines).strip()
        
        return answers
    
    def generate_report(self, results: Dict[str, TheoryFeedback]) -> str:
        """Generate human-readable grading report"""
        
        if not results:
            return "No answers to grade."
        
        total_score = sum(f.score for f in results.values()) / len(results)
        
        report = f"# 📝 Theory Grading Report\n\n"
        report += f"**Overall Score: {total_score:.1f}/100**\n\n"
        report += "---\n\n"
        
        for q_id, feedback in results.items():
            report += f"## Question {q_id.upper()}\n\n"
            report += f"**Score: {feedback.score:.1f}/100**\n\n"
            
            report += f"### Breakdown\n"
            report += f"- **Correctness:** {feedback.correctness:.2f}\n"
            report += f"- **Rigor:** {feedback.rigor:.2f}\n"
            report += f"- **Clarity:** {feedback.clarity:.2f}\n\n"
            
            if feedback.strengths:
                report += f"### ✅ Strengths\n"
                for s in feedback.strengths:
                    report += f"- {s}\n"
                report += "\n"
            
            if feedback.weaknesses:
                report += f"### ⚠️ Weaknesses\n"
                for w in feedback.weaknesses:
                    report += f"- {w}\n"
                report += "\n"
            
            if feedback.missing_concepts:
                report += f"### 🔍 Missing Concepts\n"
                for c in feedback.missing_concepts:
                    report += f"- {c}\n"
                report += "\n"
            
            if feedback.suggestions:
                report += f"### 💡 Suggestions\n{feedback.suggestions}\n\n"
            
            report += "---\n\n"
        
        return report


# ==================== CLI ====================

async def main():
    """Command-line interface"""
    import argparse
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    parser = argparse.ArgumentParser(description="Grade theory submission")
    parser.add_argument("submission_file", help="Path to theory/questions.md")
    parser.add_argument("--config", help="Questions config YAML file")
    parser.add_argument("--output", help="Output file for results (JSON)")
    
    args = parser.parse_args()
    
    # Load config
    if args.config:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    else:
        # Mock config for testing
        config = {
            "q1": {
                "question": "Sample question",
                "expected_concepts": ["concept1", "concept2"],
                "difficulty": 5.0
            }
        }
    
    # Initialize grader
    grader = TheoryGrader(
        gemini_api_key=os.getenv("GEMINI_API_KEY")
    )
    
    # Grade
    results = await grader.grade_all_questions(
        Path(args.submission_file),
        config
    )
    
    # Print report
    print(grader.generate_report(results))
    
    # Save if requested
    if args.output:
        output_data = {k: v.dict() for k, v in results.items()}
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\n✅ Results saved to {args.output}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())