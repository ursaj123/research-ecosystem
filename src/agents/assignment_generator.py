"""
Assignment Generator Agent - Creates structured GitHub repos from papers
File: src/agents/assignment_generator.py

Usage:
    python -m src.agents.assignment_generator \
        --paper-url "https://arxiv.org/abs/1706.03762" \
        --paper-title "Attention Is All You Need"
"""

import os
import yaml
import json
import asyncio
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime

import google.generativeai as genai
from github import Github, GithubException, Auth
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()


# ==================== Data Models ====================

class FunctionSpec(BaseModel):
    """Specification for a function to implement"""
    name: str
    signature: str
    docstring: str
    hints: List[str] = []
    test_cases: List[str] = []


class AssignmentSpec(BaseModel):
    """Complete assignment specification"""
    paper_title: str
    paper_url: str
    difficulty: float
    
    # Theory section
    theory_questions: List[Dict[str, str]]  # {id, question, expected_concepts}
    proofs_required: List[str] = []
    
    # Coding section
    functions_to_implement: List[FunctionSpec]
    
    # Experiments
    experiment_designs: List[str] = []
    ablations: List[str] = []
    
    # Rubric
    rubric: Dict = {}


# ==================== Assignment Generator Agent ====================

class AssignmentGeneratorAgent:
    """
    Agent responsible for:
    1. Analyzing a research paper
    2. Generating structured assignments
    3. Creating GitHub repositories with boilerplate code
    """
    
    def __init__(
        self, 
        gemini_api_key: str,
        github_token: str,
        github_username: str,
        verbose: bool = True
    ):
        # Initialize Gemini
        genai.configure(api_key=gemini_api_key)
        self.model = genai.GenerativeModel(
            'gemini-2.0-flash-exp',
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 8000,
            }
        )
        
        # Initialize GitHub
        auth = Auth.Token(github_token)
        self.gh = Github(auth=auth)
        self.user = self.gh.get_user(github_username) if github_username else self.gh.get_user()
        
        self.verbose = verbose
    
    def _log(self, message: str):
        """Print log message if verbose"""
        if self.verbose:
            print(message)
    
    async def analyze_paper(self, paper_url: str, paper_title: str) -> AssignmentSpec:
        """
        Step 1: Analyze paper and extract key concepts
        Uses Gemini to understand the paper structure
        """
        
        self._log(f"📄 Analyzing paper: {paper_title}")
        
        prompt = f"""You are an expert research supervisor creating a rigorous assignment from a research paper.

Paper: {paper_title}
URL: {paper_url}

Create a structured assignment that will take 15-25 hours to complete. The assignment should help students deeply understand the paper through implementation and theoretical analysis.

Generate the following sections:

1. **Theory Questions (5 questions)**:
   Each question should have:
   - A clear question that tests understanding
   - Expected concepts the student should mention
   - Difficulty level (1-10)

   Focus on:
   - Proving key theorems or lemmas and proofwriting them
   - Explaining core assumptions
   - Analyzing failure cases
   - Understanding mathematical intuition

2. **Coding Tasks (3-5 functions)**:
   Each function should have:
   - Function name (snake_case)
   - Type signature
   - Clear docstring explaining what to implement
   - 2-3 implementation hints
   - 2-3 test case descriptions

   Focus on:
   - Core algorithm implementations
   - Components that can be unit tested
   - Functions that build understanding

3. **Experiment Designs (2 experiments)**:
   - Experiments to validate key claims from the paper
   - Proposed ablations
   - Expected outcomes

4. **Grading Rubric**:
   Weights for theory, code, experiments
   Criteria for each section

Output ONLY valid JSON in this EXACT format (no markdown, no backticks):
{{
  "difficulty": 7.5,
  "theory_questions": [
    {{
      "id": "q1",
      "question": "Prove that...",
      "expected_concepts": ["concept1", "concept2"],
      "difficulty": 7
    }}
  ],
  "functions_to_implement": [
    {{
      "name": "function_name",
      "signature": "def function_name(arg1: type, arg2: type) -> return_type:",
      "docstring": "Clear explanation...",
      "hints": ["hint 1", "hint 2"],
      "test_cases": ["test 1 description", "test 2 description"]
    }}
  ],
  "experiment_designs": [
    "Design experiment 1...",
    "Design experiment 2..."
  ],
  "ablations": [
    "Remove component X and measure Y",
    "Vary hyperparameter Z"
  ],
  "rubric": {{
    "theory": {{"weight": 0.4, "criteria": ["correctness", "rigor", "clarity"]}},
    "code": {{"weight": 0.4, "criteria": ["correctness", "efficiency", "style"]}},
    "experiments": {{"weight": 0.2, "criteria": ["design", "controls", "interpretation"]}}
  }}
}}

CRITICAL: Output ONLY the JSON object, nothing else. No explanations, no markdown formatting."""

        # response = await self.model.generate_content_async(prompt)
        response = None

        
        # Parse JSON response
        try:
            # response_text = response.text.strip()
            # Remove markdown code blocks if present
            # response_text = response_text.replace("```json", "").replace("```", "").strip()
            response_text = r'''{
  "difficulty": 8.5,
  "theory_questions": [
    {
      "id": "q1",
      "question": "Derive the mathematical reason why the authors use a scaling factor of $1/\\sqrt{d_k}$ in the Scaled Dot-Product Attention. Specifically, if the components of $Q$ and $K$ are independent random variables with mean 0 and variance 1, prove that the variance of the dot product $Q \\cdot K$ is $d_k$, and explain how this leads to vanishing gradients in the softmax layer if not scaled.",
      "expected_concepts": [
        "Variance of independent variables",
        "Softmax saturation",
        "Gradient flow",
        "Standard deviation normalization"
      ],
      "difficulty": 7
    },
    {
      "id": "q2",
      "question": "Prove that the Multi-Head Attention mechanism can represent a single-head attention mechanism as a special case. Define the constraints on the projection matrices $W_i^Q, W_i^K, W_i^V,$ and $W^O$ such that the output is identical to a single-head attention with dimension $d_{model}$.",
      "expected_concepts": [
        "Linear projections",
        "Concatenation properties",
        "Identity transformations",
        "Dimensionality reduction"
      ],
      "difficulty": 8
    },
    {
      "id": "q3",
      "question": "Analyze the inductive bias of Positional Encodings using sine and cosine functions of different frequencies. Prove that for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$. Why is this property desirable for a sequence modeling task compared to learned absolute embeddings?",
      "expected_concpets": [
        "Trigonometric identity properties",
        "Linear transformation",
        "Relative position invariance",
        "Generalization to unseen lengths"
      ],
      "difficulty": 8
    },
    {
      "id": "q4",
      "question": "Explain the theoretical complexity of Self-Attention vs. Recurrent layers in terms of computational operations per layer and maximum path length between any two signal positions. Discuss how this affects the model's ability to learn long-range dependencies.",
      "expected_concepts": [
        "Big O complexity",
        "Parallelizable operations",
        "O(1) path length",
        "$n^2 \\cdot d$ vs $n \\cdot d^2$"
      ],
      "difficulty": 6
    },
    {
      "id": "q5",
      "question": "In the context of the Decoder, explain why 'Masked' Multi-Head Attention is mathematically necessary during training to maintain the auto-regressive property. What would happen to the loss calculation if the mask was removed?",
      "expected_concepts": [
        "Causal masking",
        "Information leakage",
        "Auto-regressive property",
        "Look-ahead bias"
      ],
      "difficulty": 5
    }
  ],
  "functions_to_implement": [
    {
      "name": "scaled_dot_product_attention",
      "signature": "def scaled_dot_product_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:",
      "docstring": "Computes the scaled dot-product attention as defined in the paper. Returns the weighted values and the attention weights (for visualization).",
      "hints": [
        "Transpose the key tensor for the dot product.",
        "Apply the mask by setting masked values to -1e9 before softmax.",
        "The scaling factor is $d_k^{-0.5}$."
      ],
      "test_cases": [
        "Check if output shape is (batch, heads, seq_len, d_v).",
        "Verify that softmax values sum to 1 across the last dimension.",
        "Ensure mask prevents interaction with future tokens in a causal mask scenario."
      ]
    },
    {
      "name": "multi_head_attention",
      "signature": "def multi_head_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, num_heads: int, d_model: int) -> torch.Tensor:",
      "docstring": "Implements the multi-head attention layer by splitting d_model into num_heads, applying attention, and concatenating results followed by a linear projection.",
      "hints": [
        "Use view and transpose to reshape tensors for parallel head computation.",
        "Ensure d_model is divisible by num_heads.",
        "Apply a final linear layer (W_o) after concatenation."
      ],
      "test_cases": [
        "Input shape (32, 10, 512) should produce output shape (32, 10, 512).",
        "Check that weights for different heads are initialized differently."
      ]
    },
    {
      "name": "positional_encoding",
      "signature": "def positional_encoding(seq_len: int, d_model: int) -> torch.Tensor:",
      "docstring": "Generates the sinusoidal positional encoding matrix of shape (seq_len, d_model).",
      "hints": [
        "Use the formula $PE(pos, 2i) = sin(pos/10000^{2i/d_{model}})$.",
        "Implement using log-space for numerical stability and efficiency.",
        "The result should be added to the embedding, not concatenated."
      ],
      "test_cases": [
        "Verify that PE(pos, 2i) and PE(pos, 2i+1) follow the sin/cos pair pattern.",
        "Ensure values are bounded between -1 and 1."
      ]
    }
  ],
  "experiment_designs": [
    "Verify the impact of head count: Train a Transformer with a fixed d_model (e.g., 512) but vary the number of heads $h \\in \\{1, 4, 8, 16, 32\\}$. Monitor training convergence speed and final BLEU score on a small translation dataset like Multi30k.",
    "Warm-up Scheduler Analysis: Compare model training stability and final performance using a standard constant learning rate versus the Inverse Square Root scheduler with warm-up steps described in Section 5.3. Plot gradient norms over time."
  ],
  "ablations": [
    "Replace Sinusoidal Positional Encodings with Learned Absolute Embeddings and measure the performance drop on sequences longer than those seen in training.",
    "Remove the scaling factor $1/\\sqrt{d_k}$ in the attention mechanism and observe if the model fails to converge for large $d_k$ values."
  ],
  "rubric": {
    "theory": {
      "weight": 0.4,
      "criteria": [
        "Mathematical rigor in proofs",
        "Correct identification of vanishing gradient issues",
        "Understanding of geometric/linear algebra properties of attention"
      ]
    },
    "code": {
      "weight": 0.4,
      "criteria": [
        "Modular implementation passing all unit tests",
        "Vectorized operations (no explicit loops over heads/sequence)",
        "Adherence to tensor dimensionality requirements"
      ]
    },
    "experiments": {
      "weight": 0.2,
      "criteria": [
        "Clear visualization of results (graphs/plots)",
        "Logical interpretation of why certain ablations performed worse",
        "Correct implementation of training hyperparameters"
      ]
    }
  }
}
'''
            spec_data = json.loads(response_text)
            
            # Convert to proper models
            functions = [FunctionSpec(**f) for f in spec_data["functions_to_implement"]]
            
            spec = AssignmentSpec(
                paper_title=paper_title,
                paper_url=paper_url,
                difficulty=spec_data.get("difficulty", 7.0),
                theory_questions=spec_data["theory_questions"],
                proofs_required=spec_data.get("proofs_required", []),
                functions_to_implement=functions,
                experiment_designs=spec_data["experiment_designs"],
                ablations=spec_data.get("ablations", []),
                rubric=spec_data["rubric"]
            )
            
            self._log(f"✅ Generated assignment spec:")
            self._log(f"   - {len(spec.theory_questions)} theory questions")
            self._log(f"   - {len(spec.functions_to_implement)} functions to implement")
            self._log(f"   - {len(spec.experiment_designs)} experiments")
            
            return spec
            
        except json.JSONDecodeError as e:
            self._log(f"❌ Failed to parse JSON response: {e}")
            self._log(f"Response was: {response.text[:500]}")
            raise
    
    def generate_boilerplate_code(self, spec: AssignmentSpec) -> Dict[str, str]:
        """
        Step 2: Generate actual Python boilerplate code
        Returns: {filename: content}
        """
        
        self._log("Generating boilerplate code...")
        
        files = {}
        
        # ==================== Main implementation file ====================
        impl_code = f'''"""
Assignment Implementation: {spec.paper_title}

Complete the TODO sections below.
Run tests with: pytest tests/

Paper: {spec.paper_url}
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List
import numpy as np


'''
        
        for func in spec.functions_to_implement:
            impl_code += f'{func.signature}\n'
            impl_code += f'    """{func.docstring}\n\n'
            impl_code += '    Hints:\n'
            for hint in func.hints:
                impl_code += f'    - {hint}\n'
            impl_code += '    """\n'
            impl_code += '    # TODO: Implement this function\n'
            impl_code += '    raise NotImplementedError("Complete this function")\n\n\n'
        
        files['src/implementation.py'] = impl_code
        
        # ==================== Test file ====================
        test_code = f'''"""
Unit tests for {spec.paper_title}

Run with: pytest tests/ -v
"""

import pytest
import torch
import numpy as np
from src.implementation import *


'''
        
        for func in spec.functions_to_implement:
            for i, test_desc in enumerate(func.test_cases):
                test_name = f"test_{func.name}_{i+1}"
                test_code += f'def {test_name}():\n'
                test_code += f'    """{test_desc}"""\n'
                test_code += '    # TODO: Implement test\n'
                test_code += '    pass\n\n\n'
        
        files['tests/test_implementation.py'] = test_code
        
        # ==================== Theory questions markdown ====================
        theory_md = f'# Theory Questions - {spec.paper_title}\n\n'
        theory_md += f'Paper: [{spec.paper_title}]({spec.paper_url})\n\n'
        theory_md += '**Instructions**: Answer each question below. Use clear mathematical notation and explain your reasoning.\n\n'
        theory_md += '---\n\n'
        
        for q in spec.theory_questions:
            theory_md += f'## Question {q["id"].upper()}\n\n'
            theory_md += f'**Difficulty**: {q["difficulty"]}/10\n\n'
            theory_md += f'{q["question"]}\n\n'
            theory_md += '**Your Answer:**\n\n'
            theory_md += '[Write your answer here. Use LaTeX for math: $equation$]\n\n'
            theory_md += '---\n\n'
        
        files['theory/questions.md'] = theory_md
        
        # ==================== Experiment design ====================
        exp_md = f'# Experiment Design - {spec.paper_title}\n\n'
        exp_md += f'Paper: [{spec.paper_title}]({spec.paper_url})\n\n'
        exp_md += '**Instructions**: Design experiments to validate the paper\'s claims.\n\n'
        exp_md += '---\n\n'
        
        for i, exp in enumerate(spec.experiment_designs, 1):
            exp_md += f'## Experiment {i}\n\n'
            exp_md += f'**Goal**: {exp}\n\n'
            exp_md += '**Your Design:**\n\n'
            exp_md += '1. **Setup**: [Describe your experimental setup]\n'
            exp_md += '2. **Controls**: [What controls will you use?]\n'
            exp_md += '3. **Metrics**: [What will you measure?]\n'
            exp_md += '4. **Expected Results**: [What do you expect to see?]\n\n'
            exp_md += '---\n\n'
        
        if spec.ablations:
            exp_md += '## Ablation Studies\n\n'
            exp_md += 'Proposed ablations:\n\n'
            for abl in spec.ablations:
                exp_md += f'- {abl}\n'
            exp_md += '\n**Your Ablation Plan:**\n\n[Design your ablation study]\n\n'
        
        files['experiments/design.md'] = exp_md
        
        # ==================== README ====================
        readme = f'# {spec.paper_title} - Assignment\n\n'
        readme += f'📄 **Paper**: [{spec.paper_title}]({spec.paper_url})\n\n'
        readme += f'⭐ **Difficulty**: {spec.difficulty}/10\n\n'
        readme += f'⏱️ **Estimated Time**: 15-25 hours\n\n'
        readme += '## Overview\n\n'
        readme += 'This assignment will help you deeply understand the paper through:\n'
        readme += '- **Theory**: Proving key theorems and understanding assumptions\n'
        readme += '- **Implementation**: Building core components from scratch\n'
        readme += '- **Experiments**: Validating claims through empirical testing\n\n'
        readme += '## Structure\n\n'
        readme += '```\n'
        readme += '├── src/\n'
        readme += '│   └── implementation.py    # Your code goes here\n'
        readme += '├── tests/\n'
        readme += '│   └── test_implementation.py\n'
        readme += '├── theory/\n'
        readme += '│   └── questions.md         # Answer theory questions here\n'
        readme += '├── experiments/\n'
        readme += '│   └── design.md            # Design experiments here\n'
        readme += '└── rubric.yaml              # Grading criteria\n'
        readme += '```\n\n'
        readme += '## Getting Started\n\n'
        readme += '1. **Read the paper**: Understand the core concepts\n'
        readme += '2. **Answer theory questions**: `theory/questions.md`\n'
        readme += '3. **Implement functions**: Complete TODOs in `src/implementation.py`\n'
        readme += '4. **Run tests**: `pytest tests/ -v`\n'
        readme += '5. **Design experiments**: `experiments/design.md`\n\n'
        readme += '## Submission\n\n'
        readme += '1. Complete all TODOs\n'
        readme += '2. Ensure all tests pass\n'
        readme += '3. Fill in all markdown answers\n'
        readme += '4. Open a PR titled: `Submission: [Your GitHub Username]`\n\n'
        readme += '## Grading\n\n'
        readme += f'- **Theory**: {spec.rubric.get("theory", {}).get("weight", 0.4) * 100:.0f}%\n'
        readme += f'- **Code**: {spec.rubric.get("code", {}).get("weight", 0.4) * 100:.0f}%\n'
        readme += f'- **Experiments**: {spec.rubric.get("experiments", {}).get("weight", 0.2) * 100:.0f}%\n\n'
        readme += 'See `rubric.yaml` for detailed criteria.\n\n'
        readme += '## Questions?\n\n'
        readme += 'Use the AI Mentor chat to discuss your approach!\n'
        
        files['README.md'] = readme
        
        # ==================== Rubric YAML ====================
        rubric_yaml = yaml.dump(spec.rubric, default_flow_style=False, sort_keys=False)
        files['rubric.yaml'] = rubric_yaml
        
        # ==================== requirements.txt ====================
        requirements = '''torch>=2.0.0
numpy>=1.24.0
pytest>=7.4.0
hypothesis>=6.80.0
'''
        files['requirements.txt'] = requirements
        
        # ==================== .gitignore ====================
        gitignore = '''# Python
__pycache__/
*.py[cod]
*.so

# Virtual env
venv/
.venv/

# IDE
.vscode/
.idea/

# Jupyter
.ipynb_checkpoints/

# OS
.DS_Store
'''
        files['.gitignore'] = gitignore
        
        self._log(f"✅ Generated {len(files)} files")
        
        return files
    
    def create_github_repo(self, spec: AssignmentSpec, files: Dict[str, str]) -> str:
        """
        Step 3: Create GitHub repository and push files
        Returns: repo URL
        """
        
        # Generate repo name
        repo_name = f"assignment-{spec.paper_title.lower().replace(' ', '-').replace(':', '')}"
        repo_name = repo_name[:100]  # GitHub limit
        
        self._log(f"🚀 Creating GitHub repo: {repo_name}")
        
        try:
            # Create repo
            repo = self.user.create_repo(
                name=repo_name,
                description=f"Assignment for: {spec.paper_title} (Difficulty: {spec.difficulty}/10)",
                private=False,
                auto_init=True
            )
            
            self._log(f"✅ Repo created: {repo.html_url}")
            
            # Wait a moment for repo to initialize
            import time
            time.sleep(2)
            
            # Push all files
            for filepath, content in files.items():
                try:
                    repo.create_file(
                        path=filepath,
                        message=f"Add {filepath}",
                        content=content,
                        branch="main"
                    )
                    self._log(f"   ✓ Added {filepath}")
                except GithubException as e:
                    self._log(f"   ⚠️ Warning: Could not add {filepath}: {e}")
            
            self._log(f"✅ Assignment repo ready: {repo.html_url}")
            
            return repo.html_url
            
        except GithubException as e:
            if "name already exists" in str(e):
                self._log(f"⚠️ Repo already exists: {repo_name}")
                self._log(f"   Delete it first or use a different paper")
                # Try to get existing repo
                try:
                    repo = self.user.get_repo(repo_name)
                    return repo.html_url
                except:
                    pass
            raise
    
    async def generate_full_assignment(
        self, 
        paper_url: str, 
        paper_title: str
    ) -> Dict:
        """
        Main entry point: paper -> complete GitHub repo
        """
        
        self._log(f"\n{'='*60}")
        self._log(f"🎓 Assignment Generation Started")
        self._log(f"{'='*60}\n")
        
        # Step 1: Analyze paper
        spec = await self.analyze_paper(paper_url, paper_title)
        
        # Step 2: Generate code
        files = self.generate_boilerplate_code(spec)
        
        # Step 3: Create GitHub repo
        repo_url = self.create_github_repo(spec, files)
        
        self._log(f"\n{'='*60}")
        self._log(f"✅ Assignment Generation Complete!")
        self._log(f"{'='*60}\n")
        self._log(f"📦 Repository: {repo_url}")
        self._log(f"📊 Assignment Stats:")
        self._log(f"   - Difficulty: {spec.difficulty}/10")
        self._log(f"   - Theory Questions: {len(spec.theory_questions)}")
        self._log(f"   - Functions: {len(spec.functions_to_implement)}")
        self._log(f"   - Experiments: {len(spec.experiment_designs)}")
        self._log(f"\n💡 Next: Clone the repo and start working!")
        
        return {
            "spec": spec.dict(),
            "repo_url": repo_url,
            "files_generated": list(files.keys())
        }


# ==================== CLI ====================

async def main():
    """Command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate assignment from research paper")
    parser.add_argument("--paper-url", required=True, help="arXiv URL of the paper")
    parser.add_argument("--paper-title", required=True, help="Title of the paper")
    parser.add_argument("--verbose", action="store_true", default=True, help="Verbose output")
    
    args = parser.parse_args()
    
    # Initialize agent
    agent = AssignmentGeneratorAgent(
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        github_token=os.getenv("GITHUB_TOKEN"),
        github_username=os.getenv("GITHUB_ORG"),
        verbose=args.verbose
    )
    
    # Generate assignment
    result = await agent.generate_full_assignment(
        paper_url=args.paper_url,
        paper_title=args.paper_title
    )
    
    print(f"\n✅ Done! Repository URL: {result['repo_url']}")


if __name__ == "__main__":
    asyncio.run(main())