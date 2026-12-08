"""
RAGAS evaluation of the hybrid agent
====================================
Runs every question in eval/eval_dataset.json through the agent, collects the
tool outputs it used as contexts, and scores faithfulness, answer relevancy,
context precision and answer correctness. Needs OPENAI_API_KEY.

Run: python eval/build_eval_set.py && python eval/evaluate.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT_DIR = ROOT / "outputs" / "eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

import os
import json
import asyncio
import pandas as pd
from datasets import Dataset
import matplotlib.pyplot as plt

# Ragas Evaluators
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    answer_correctness, # Ground Truth Correctness
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Hybrid agent hook
from agent import process_turn

async def generate_pipeline_responses(eval_data_path):
    print(f"Loading '{eval_data_path}'...")
    with open(eval_data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    results = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []       
    }
    
    print(f"Executing Agent Pipeline on {len(data)} test questions...")
    for idx, row in enumerate(data):
        q = row["question"]
        gt = row["ground_truth"]
        print(f"\n[{idx+1}/{len(data)}] Q: {q}")
        
        # Fresh history per question to isolate results
        raw_messages = []
        final_answer = ""
        
        # Async generation loop
        async for state in process_turn(q, raw_messages):
            final_answer = state["response"]
            
        # Extract RAG/MCP context strings hidden in the conversation array
        contexts = []
        for msg in raw_messages:
            if isinstance(msg, dict) and msg.get("role") == "tool":
                contexts.append(str(msg.get("content")))
                
        # Ragas requires at least one context string block per turn
        if not contexts:
            contexts = ["No external data retrieved. The agent answered from memory."]
            
        print(f"    -> Response: {final_answer[:100]}...")
        print(f"    -> Retrieved {len(contexts)} tool chunks.")
        
        # Standard schema format mapping
        results["question"].append(q)
        results["answer"].append(final_answer)
        results["contexts"].append(contexts)
        results["ground_truth"].append(gt)

    return Dataset.from_dict(results)

async def main():
    # Attempt to pull evaluation inputs and generate model runs
    dataset = await generate_pipeline_responses(ROOT / "eval" / "eval_dataset.json")
    
    print("\n--- Running RAGAS Evaluation Loop ---")
    print("Metrics running: Faithfulness, Answer Relevancy, Context Precision, Answer Correctness")
    
    
    # Initialize explicit, compatible wrappers for Ragas 0.4+
    eval_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini"))
    eval_embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-ada-002"))

    # Run the core evaluate() function provided by the Ragas framework
    try:
        # Standard Ragas <= 0.2 format handling
        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                answer_correctness
            ],
            llm=eval_llm,
            embeddings=eval_embeddings
        )
    except Exception as e:
        print(f"Initial ragas evaluate attempt failed (often a v0.2+ naming mismatch): {e}")
        print("Retrying with Ragas v0.2+ Dataset naming scheme ('user_input', 'response', etc.)...")
        df = dataset.to_pandas()
        df.rename(columns={
            "question": "user_input",
            "answer": "response",
            "contexts": "retrieved_contexts",
            "ground_truth": "reference"
        }, inplace=True)
        dataset_v2 = Dataset.from_pandas(df)
        
        result = evaluate(
            dataset_v2,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                answer_correctness
            ],
            llm=eval_llm,
            embeddings=eval_embeddings
        )

    print("\n===============================")
    print("        Final Scores           ")
    print("===============================\n")
    print(result)
    
    # Persist the dataframe output metrics
    df_results = result.to_pandas()
    out_csv = OUT_DIR / "evaluation_scores.csv"
    df_results.to_csv(out_csv, index=False)
    print(f"\n[+] Detailed metric logs saved to '{out_csv}'")
    
    # Try generating visualization chart
    try:
        plot_radar_chart(df_results)
    except Exception as e:
        print(f"Could not generate radar chart: {e}")

def plot_radar_chart(df):
    """Generates an aesthetic Radar plot of the evaluation means."""
    import numpy as np
    
    # filter for float values only (ignoring text/id columns)
    numeric_cols = df.select_dtypes(include=['float64', 'float32']).columns
    means = df[numeric_cols].mean().to_dict()
    
    if not means:
        print("No numeric columns found for rendering the chart.")
        return
        
    labels = list(means.keys())
    values = list(means.values())
    
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    
    # Close the ring for Mathplotlib
    values += values[:1]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.fill(angles, values, color='indigo', alpha=0.25)
    ax.plot(angles, values, color='indigo', linewidth=2)
    
    ax.set_yticklabels([0.2, 0.4, 0.6, 0.8])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([l.replace('_', ' ').title() for l in labels], size=10, weight='bold')
    
    plt.title("RAGAS Benchmark Performance", size=15, pad=20, weight='bold')
    
    plt.savefig(OUT_DIR / "ragas_aggregate.png", bbox_inches='tight', dpi=300)
    print(f"[+] Radar chart saved to {OUT_DIR / 'ragas_aggregate.png'}")

if __name__ == "__main__":
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
