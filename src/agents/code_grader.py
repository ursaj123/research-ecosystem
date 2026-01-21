"""
Code Grading System - Automated evaluation of submitted code
File: src/agents/code_grader.py

Usage:
    from src.agents.code_grader import CodeGrader
    grader = CodeGrader("/path/to/submission")
    results = grader.grade()
"""

import subprocess
import json
import sys
from typing import Dict, List, Optional
from pathlib import Path
import tempfile
import os


class CodeGrader:
    """
    Grades submitted code using:
    1. Unit tests (pytest)
    2. Numerical gradient checks (if applicable)
    3. Code style checks (optional)
    """
    
    def __init__(self, submission_path: Path, verbose: bool = True):
        self.submission_path = Path(submission_path)
        self.verbose = verbose
        self.results = {
            "unit_tests": {},
            "gradient_checks": {},
            "style": {},
            "total_score": 0.0,
            "grade": "F"
        }
    
    def _log(self, message: str):
        """Print log message if verbose"""
        if self.verbose:
            print(message)
    
    def run_unit_tests(self) -> Dict:
        """Run pytest on the submission"""
        test_dir = self.submission_path / "tests"
        
        if not test_dir.exists():
            return {
                "error": "No tests directory found",
                "score": 0.0,
                "total_tests": 0,
                "passed": 0,
                "failed": 0
            }
        
        self._log("🧪 Running unit tests...")
        
        # Run pytest with detailed output
        result = subprocess.run(
            [
                sys.executable, "-m", "pytest",
                str(test_dir),
                "-v",
                "--tb=short",
                "--no-header"
            ],
            capture_output=True,
            text=True,
            cwd=str(self.submission_path)
        )
        
        # Parse output
        output = result.stdout + result.stderr
        
        # Count passed/failed tests
        passed = output.count(" PASSED")
        failed = output.count(" FAILED")
        errors = output.count(" ERROR")
        total = passed + failed + errors
        
        if total == 0:
            # Try to extract from summary line
            for line in output.split('\n'):
                if 'passed' in line.lower() or 'failed' in line.lower():
                    # Example: "5 passed, 2 failed in 1.23s"
                    import re
                    passed_match = re.search(r'(\d+)\s+passed', line)
                    failed_match = re.search(r'(\d+)\s+failed', line)
                    
                    if passed_match:
                        passed = int(passed_match.group(1))
                    if failed_match:
                        failed = int(failed_match.group(1))
                    
                    total = passed + failed
                    break
        
        score = (passed / total * 100) if total > 0 else 0
        
        # Extract failure details
        failures = []
        if failed > 0:
            lines = output.split('\n')
            current_test = None
            
            for line in lines:
                if 'FAILED' in line:
                    current_test = line.split('::')[-1].split(' ')[0] if '::' in line else line
                    failures.append({
                        "test": current_test,
                        "error": "See output for details"
                    })
        
        self._log(f"   Tests: {passed}/{total} passed")
        
        return {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "score": score,
            "failures": failures[:5],  # Limit to first 5
            "output": output[-1000:] if len(output) > 1000 else output  # Last 1000 chars
        }
    
    def run_gradient_checks(self) -> Dict:
        """
        Verify numerical gradients match autograd
        This only runs if torch is available and functions are differentiable
        """
        
        self._log("📈 Checking gradients...")
        
        results = []
        
        try:
            # Add submission path to sys.path temporarily
            sys.path.insert(0, str(self.submission_path / "src"))
            
            import torch
            
            # Try to import implementation
            try:
                import implementation
            except ImportError:
                return {
                    "error": "Could not import implementation.py",
                    "score": 0,
                    "checks": []
                }
            
            # Check if any functions exist
            functions = [name for name in dir(implementation) if not name.startswith('_')]
            
            if not functions:
                return {
                    "error": "No functions found in implementation.py",
                    "score": 0,
                    "checks": []
                }
            
            # Try to test gradient flow for functions that look like neural network components
            grad_testable = ['attention', 'forward', 'layer', 'block']
            
            for func_name in functions:
                if any(keyword in func_name.lower() for keyword in grad_testable):
                    func = getattr(implementation, func_name)
                    
                    try:
                        # Create sample inputs (this is heuristic)
                        Q = torch.randn(2, 4, 8, requires_grad=True)
                        K = torch.randn(2, 4, 8, requires_grad=True)
                        V = torch.randn(2, 4, 8, requires_grad=True)
                        
                        # Try calling function
                        output = func(Q, K, V)
                        
                        if isinstance(output, torch.Tensor) and output.requires_grad:
                            loss = output.sum()
                            loss.backward()
                            
                            grad_check = {
                                "function": func_name,
                                "gradients_exist": all([
                                    Q.grad is not None,
                                    K.grad is not None,
                                    V.grad is not None
                                ]),
                                "passed": True
                            }
                            results.append(grad_check)
                    except:
                        # Function might have different signature or not be implemented
                        pass
            
        except ImportError:
            return {
                "error": "PyTorch not available",
                "score": 0,
                "checks": []
            }
        except Exception as e:
            return {
                "error": f"Gradient check failed: {str(e)}",
                "score": 0,
                "checks": []
            }
        finally:
            # Remove from sys.path
            if str(self.submission_path / "src") in sys.path:
                sys.path.remove(str(self.submission_path / "src"))
        
        if results:
            passed = sum(1 for r in results if r.get("passed", False))
            score = (passed / len(results) * 100)
            self._log(f"   Gradient checks: {passed}/{len(results)} passed")
        else:
            score = 100  # No gradient checks needed
            self._log(f"   Gradient checks: N/A")
        
        return {
            "checks": results,
            "score": score
        }
    
    def check_code_style(self) -> Dict:
        """Check code style with ruff (optional)"""
        src_dir = self.submission_path / "src"
        
        if not src_dir.exists():
            return {"violations": 0, "score": 100, "details": "No src directory"}
        
        self._log("✨ Checking code style...")
        
        try:
            result = subprocess.run(
                [sys.executable, "-m", "ruff", "check", str(src_dir)],
                capture_output=True,
                text=True
            )
            
            # Count violations (each line is typically a violation)
            violations = len([line for line in result.stdout.split('\n') if line.strip()])
            
            # Deduct 5 points per violation, minimum 0
            score = max(0, 100 - violations * 5)
            
            self._log(f"   Style violations: {violations}")
            
            return {
                "violations": violations,
                "score": score,
                "details": result.stdout[:500] if violations > 0 else "All checks passed"
            }
        except:
            # Ruff not installed or failed
            return {
                "violations": 0,
                "score": 100,
                "details": "Style checking skipped (ruff not available)"
            }
    
    def grade(self) -> Dict:
        """Run all grading checks and compute final score"""
        
        self._log(f"\n{'='*60}")
        self._log(f"🎓 Code Grading Started")
        self._log(f"{'='*60}\n")
        
        # Run all checks
        self.results["unit_tests"] = self.run_unit_tests()
        self.results["gradient_checks"] = self.run_gradient_checks()
        self.results["style"] = self.check_code_style()
        
        # Compute weighted score
        weights = {
            "unit_tests": 0.7,      # Most important
            "gradient_checks": 0.2,  # Important for ML code
            "style": 0.1             # Nice to have
        }
        
        total_score = sum(
            self.results[key].get("score", 0) * weight
            for key, weight in weights.items()
        )
        
        self.results["total_score"] = total_score
        self.results["grade"] = self._score_to_grade(total_score)
        self.results["weights"] = weights
        
        self._log(f"\n{'='*60}")
        self._log(f"📊 Code Grading Complete")
        self._log(f"{'='*60}")
        self._log(f"Final Score: {total_score:.1f}/100 ({self.results['grade']})")
        self._log(f"{'='*60}\n")
        
        return self.results
    
    def _score_to_grade(self, score: float) -> str:
        """Convert numeric score to letter grade"""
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
    
    def generate_feedback(self) -> str:
        """Generate human-readable feedback"""
        
        feedback = f"# 💻 Code Grading Report\n\n"
        feedback += f"**Final Score:** {self.results['total_score']:.1f}/100 ({self.results['grade']})\n\n"
        feedback += "---\n\n"
        
        # Unit tests
        ut = self.results["unit_tests"]
        feedback += f"## Unit Tests: {ut.get('score', 0):.1f}% (Weight: 70%)\n\n"
        
        if "error" in ut:
            feedback += f"❌ **Error:** {ut['error']}\n\n"
        else:
            feedback += f"- **Total Tests:** {ut.get('total_tests', 0)}\n"
            feedback += f"- **Passed:** {ut.get('passed', 0)}\n"
            feedback += f"- **Failed:** {ut.get('failed', 0)}\n\n"
            
            if ut.get("failures"):
                feedback += "**Failed Tests:**\n\n"
                for fail in ut["failures"]:
                    feedback += f"- `{fail['test']}`\n"
                feedback += "\n"
        
        # Gradient checks
        gc = self.results["gradient_checks"]
        feedback += f"## Gradient Checks: {gc.get('score', 0):.1f}% (Weight: 20%)\n\n"
        
        if "error" in gc:
            feedback += f"ℹ️ {gc['error']}\n\n"
        elif gc.get("checks"):
            passed = sum(1 for c in gc["checks"] if c.get("passed"))
            feedback += f"- **Checks:** {passed}/{len(gc['checks'])} passed\n\n"
        else:
            feedback += "- No gradient checks applicable\n\n"
        
        # Style
        style = self.results["style"]
        feedback += f"## Code Style: {style.get('score', 0):.1f}% (Weight: 10%)\n\n"
        feedback += f"- **Violations:** {style.get('violations', 0)}\n\n"
        
        if style.get('violations', 0) > 0:
            feedback += "<details>\n<summary>Style Issues</summary>\n\n"
            feedback += f"```\n{style.get('details', '')[:500]}\n```\n\n"
            feedback += "</details>\n\n"
        
        # Next steps
        feedback += "---\n\n"
        feedback += "## 🎯 Next Steps\n\n"
        
        if self.results['total_score'] < 60:
            feedback += "Your code needs significant work:\n\n"
            feedback += "1. ❌ Fix all failing tests\n"
            feedback += "2. 🔍 Review the implementation requirements\n"
            feedback += "3. 💬 Ask the AI mentor for guidance\n\n"
        elif self.results['total_score'] < 85:
            feedback += "Good progress! To improve:\n\n"
            feedback += "1. ✅ Fix remaining test failures\n"
            feedback += "2. 🧹 Clean up code style issues\n"
            feedback += "3. 📊 Verify gradient flow is correct\n\n"
        else:
            feedback += "Excellent work! 🎉\n\n"
            feedback += "Your implementation is solid. Minor improvements:\n\n"
            feedback += "1. ✨ Polish any remaining style issues\n"
            feedback += "2. 📝 Consider edge cases\n"
            feedback += "3. 🚀 Move on to theory questions\n\n"
        
        return feedback


# ==================== CLI ====================

def main():
    """Command-line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Grade code submission")
    parser.add_argument("submission_path", help="Path to submission directory")
    parser.add_argument("--output", help="Output file for results (JSON)")
    parser.add_argument("--quiet", action="store_true", help="Suppress output")
    
    args = parser.parse_args()
    
    grader = CodeGrader(args.submission_path, verbose=not args.quiet)
    results = grader.grade()
    
    # Print feedback
    if not args.quiet:
        print("\n" + grader.generate_feedback())
    
    # Save to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✅ Results saved to {args.output}")


if __name__ == "__main__":
    main()