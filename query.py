from src.retrieval.retriever import HybridRetriever
from src.generation.generator import generate_answer
from rich import print

def run():
    retriever = HybridRetriever()
    
    # Use the same client instance already open in retriever
    all_points = retriever.client.scroll("legal_docs", limit=10000)[0]
    chunks = [p.payload for p in all_points]
    retriever.build_bm25_index(chunks)

    while True:
        query = input("\nAsk a question (or 'quit'): ").strip()
        if query.lower() == "quit":
            break
        retrieved = retriever.retrieve(query, top_k=10)
        result    = generate_answer(query, retrieved)
        print(f"\n[bold green]Answer:[/bold green] {result['answer']}")
        print(f"[bold yellow]Confidence:[/bold yellow] {result['confidence']}")
        print(f"[bold blue]Sources:[/bold blue]")
        for s in result["sources"]:
            print(f"  - {s['source']}, page {s['page']}")

if __name__ == "__main__":
    run()
