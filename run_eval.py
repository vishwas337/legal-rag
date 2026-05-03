import json
from src.retrieval.retriever import HybridRetriever
from src.generation.generator import generate_answer
from rich.console import Console

console = Console()

def load_eval_questions(path="eval_questions.json"):
    with open(path, 'r') as f:
        return json.load(f)

def check_answer(result, expected):
    """Simple heuristic: did the answer reject correctly or contain key terms?"""
    answer = result['answer'].lower()
    
    # Check if it's supposed to be NOT_IN_DOCUMENT
    if expected['expected_answer'] == "NOT_IN_DOCUMENT":
        if "not found" in answer or "not in" in answer:
            return "PASS", "Correctly rejected"
        else:
            return "FAIL", "Should have rejected but answered"
    
    # Check if answer contains key terms from expected answer
    expected_lower = expected['expected_answer'].lower()
    key_terms = [term.strip() for term in expected_lower.split('/')]
    
    if any(term in answer for term in key_terms):
        return "PASS", "Contains expected content"
    else:
        return "FAIL", f"Missing expected terms: {expected_lower}"

def run_eval():
    console.print("\n[bold cyan]Loading RAG system...[/bold cyan]")
    
    # Initialize retriever (reuse its client instead of creating a new one)
    retriever = HybridRetriever()
    all_points = retriever.client.scroll("legal_docs", limit=10000)[0]
    chunks = [p.payload for p in all_points]
    retriever.build_bm25_index(chunks)
    
    console.print(f"[green]✓[/green] Loaded {len(chunks)} chunks\n")
    
    # Load questions
    questions = load_eval_questions()
    
    # Run eval
    results = []
    passed = 0
    failed = 0
    
    console.print("[bold cyan]Running evaluation...[/bold cyan]\n")
    
    for q in questions:
        console.print(f"[bold]Q{q['id']}:[/bold] {q['question']}")
        
        # Get answer
        retrieved = retriever.retrieve(q['question'], top_k=10)
        result = generate_answer(q['question'], retrieved)
        
        # Check correctness
        status, reason = check_answer(result, q)
        
        if status == "PASS":
            passed += 1
            console.print(f"[green]✓ PASS[/green] - {reason}")
        else:
            failed += 1
            console.print(f"[red]✗ FAIL[/red] - {reason}")
            console.print(f"  [dim]Got: {result['answer'][:100]}...[/dim]")
        
        results.append({
            'id': q['id'],
            'question': q['question'],
            'status': status,
            'reason': reason,
            'answer': result['answer'],
            'confidence': result['confidence']
        })
        
        console.print()
    
    # Summary
    console.print("\n" + "="*60)
    console.print(f"[bold]RESULTS:[/bold]")
    console.print(f"[green]Passed: {passed}/{len(questions)}[/green]")
    console.print(f"[red]Failed: {failed}/{len(questions)}[/red]")
    console.print(f"[cyan]Accuracy: {passed/len(questions)*100:.1f}%[/cyan]")
    console.print("="*60 + "\n")
    
    # Save results
    with open('eval_results.json', 'w') as f:
        json.dump({
            'total': len(questions),
            'passed': passed,
            'failed': failed,
            'accuracy': passed/len(questions),
            'results': results
        }, f, indent=2)
    
    console.print("[green]Results saved to eval_results.json[/green]")

if __name__ == "__main__":
    run_eval()
