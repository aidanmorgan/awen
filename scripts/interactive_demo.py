#!/usr/bin/env python3
"""Interactive chat demo for Awen pipeline.

Demonstrates end-to-end fact extraction, normalization, and entity resolution
using all three trained MLX models. Builds up a knowledge graph incrementally
from multiple user statements.

Usage:
    uv run python scripts/interactive_demo.py
"""

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from awen.pipeline.inference import AwenPipeline

if TYPE_CHECKING:
    from awen.schemas.stage1 import RawFactSet
    from awen.schemas.stage2 import OntologyFactSet
    from awen.schemas.stage3 import IntegratedKnowledgeGraph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def print_separator() -> None:
    """Print a visual separator."""
    print("\n" + "=" * 80 + "\n")


def display_raw_facts(raw_facts: "RawFactSet") -> None:
    """Display extracted facts in a readable format."""
    print("STAGE 1: Extracted Facts")
    print("-" * 80)

    if raw_facts.referenced_entities:
        print(f"\nEntities Found ({len(raw_facts.referenced_entities)}):")
        for entity in raw_facts.referenced_entities:
            print(
                f"  - {entity.mention} ({entity.inferred_type}) [confidence: {entity.confidence:.2f}]"
            )

    if raw_facts.facts:
        print(f"\nFacts Extracted ({len(raw_facts.facts)}):")
        for fact in raw_facts.facts:
            print(f"  - {fact.surface_form}")
            print(f"    Domain: {fact.fact_domain}, Relation: {fact.relation_type}")
            print(f"    Confidence: {fact.confidence:.2f}")
    else:
        print("\n  (No facts extracted)")


def display_ontology_facts(ontology_facts: "OntologyFactSet") -> None:
    """Display normalized ontology facts."""
    print("\nSTAGE 2: Normalized Ontology")
    print("-" * 80)

    if ontology_facts.referenced_entities:
        print(f"\nNormalized Entities ({len(ontology_facts.referenced_entities)}):")
        for entity in ontology_facts.referenced_entities:
            print(f"  - {entity.canonical_name}")
            print(f"    Type: {entity.ontology_type}")
            print(f"    UUID: {entity.entity_uuid}")

    if ontology_facts.ontology_facts:
        print(f"\nOntology Facts ({len(ontology_facts.ontology_facts)}):")
        for fact in ontology_facts.ontology_facts:
            print(f"  - {fact.predicate.label}")
            print(f"    Subject: {fact.subject.entity_uuid}")
            print(f"    Predicate: {fact.predicate.uri}")
            print(f"    Confidence: {fact.confidence:.2f}")
    else:
        print("\n  (No ontology facts)")


def display_knowledge_graph(kg: "IntegratedKnowledgeGraph") -> None:
    """Display the integrated knowledge graph."""
    print("\nSTAGE 3: Integrated Knowledge Graph")
    print("-" * 80)

    print(f"\nSpeaker: {kg.speaker_id}")
    print(f"Fragments Processed: {len(kg.source_fragments)}")

    if kg.entities:
        print(f"\nMerged Entities ({len(kg.entities)}):")
        for entity in kg.entities:
            print(f"  - {entity.canonical_name} ({entity.entity_type})")
            if entity.aliases:
                print(f"    Aliases: {', '.join(entity.aliases)}")
            print(f"    Confidence: {entity.confidence:.2f}")
            print(f"    Source IDs: {', '.join(entity.source_entity_ids)}")

    if kg.facts:
        print(f"\nIntegrated Facts ({len(kg.facts)}):")
        for fact in kg.facts:
            print(f"  - {fact.predicate_label}")
            print(f"    Subject: {fact.subject_uuid}")
            print(f"    Confidence: {fact.confidence:.2f}")
            print(f"    Sources: {len(fact.source_fragments)} fragment(s)")
    else:
        print("\n  (No integrated facts yet)")


def save_knowledge_graph(kg: "IntegratedKnowledgeGraph", output_path: Path) -> None:
    """Save knowledge graph to JSON file."""
    with open(output_path, "w") as f:
        json.dump(kg.model_dump(), f, indent=2, default=str)
    print(f"\nKnowledge graph saved to: {output_path}")


def main() -> None:
    """Run interactive demo."""
    print_separator()
    print("AWEN Interactive Demo")
    print("End-to-end fact extraction and knowledge graph building")
    print_separator()

    print("Loading all three MLX models...")
    print("  Stage 1: Fact Extractor")
    print("  Stage 2: Ontology Normalizer")
    print("  Stage 3: Entity Resolver")
    print()

    pipeline = AwenPipeline()

    print("Models loaded successfully!")
    print_separator()

    print("INSTRUCTIONS:")
    print("  - Enter statements about yourself in first person")
    print("  - The system will extract facts and build a knowledge graph")
    print("  - Type 'quit' to exit and save the knowledge graph")
    print("  - Type 'show' to display the current knowledge graph")
    print_separator()

    statement_count: int = 0

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nExiting...")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("\nExiting demo...")
            break

        if user_input.lower() == "show":
            print_separator()
            display_knowledge_graph(pipeline.knowledge_graph)
            print_separator()
            continue

        statement_count += 1
        print(f"\nProcessing statement {statement_count}...")

        try:
            result = pipeline.process_statement(user_input)

            print_separator()

            display_raw_facts(result["raw_facts"])
            display_ontology_facts(result["ontology_facts"])
            display_knowledge_graph(result["knowledge_graph"])

            print_separator()

        except Exception as e:
            logger.error(f"Error processing statement: {e}", exc_info=True)
            print(f"\nError: {e}")
            print("Please try again.")

    if statement_count > 0:
        output_path = Path("data/knowledge_graph_demo.json")
        save_knowledge_graph(pipeline.knowledge_graph, output_path)

    print_separator()
    print("Session Summary:")
    print(f"  - Statements processed: {statement_count}")
    print(f"  - Entities in graph: {len(pipeline.knowledge_graph.entities)}")
    print(f"  - Facts in graph: {len(pipeline.knowledge_graph.facts)}")
    print(f"  - Fragments: {len(pipeline.knowledge_graph.source_fragments)}")
    print_separator()

    print("Thank you for using Awen!")


if __name__ == "__main__":
    main()
