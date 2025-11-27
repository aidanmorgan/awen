"""Inference pipeline for Awen using trained MLX models.

Provides end-to-end inference from text to integrated knowledge graph.
"""

import json
import logging
from pathlib import Path
from typing import Any, TypedDict
from uuid import uuid4

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from awen.schemas.stage1 import Fact, RawFactSet, ReferencedEntity
from awen.schemas.stage2 import (
    EntityReference,
    NormalizedEntity,
    OntologyFact,
    OntologyFactSet,
    Predicate,
    Provenance,
)
from awen.schemas.stage3 import IntegratedFact, IntegratedKnowledgeGraph, MergedEntity

logger = logging.getLogger(__name__)


class EntityMatchResult(TypedDict):
    """Result of entity matching check.

    Used by Stage3Inference.check_entity_match() to return structured
    match results with confidence and reasoning.
    """

    match: bool
    confidence: float
    reason: str


def _extract_json_from_markdown(response: str) -> str:
    """Remove markdown code fences from LLM response.

    Args:
        response: Raw response string that may contain markdown code blocks

    Returns:
        Clean JSON string without markdown formatting
    """
    response = response.strip()
    if response.startswith("```json"):
        response = response[7:]
    if response.startswith("```"):
        response = response[3:]
    if response.endswith("```"):
        response = response[:-3]
    return response.strip()


class Stage1Inference:
    """Stage 1: Extract facts from text using MLX LoRA model."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path: Path = Path("models/stage1/adapters"),
    ):
        """Initialize Stage 1 inference.

        Args:
            model_path: Base model path
            adapter_path: Path to trained LoRA adapters
        """
        logger.info(f"Loading Stage 1 model: {model_path}")
        logger.info(f"Loading adapters from: {adapter_path}")

        self.model, self.tokenizer = load(
            model_path,
            adapter_path=str(adapter_path),
        )

        self.system_prompt = """You are a fact extraction assistant. Given a first-person statement from a conversation, extract all explicitly stated facts about the speaker.

For each fact, identify:
- The domain (e.g., identity.core, relationships.family, professional.employment)
- The relation type (e.g., has_name, has_age, lives_in, works_at)
- A natural language surface form
- Any referenced entities (people, places, pets, organizations)
- Temporal marker if present (current, historical, recurring, future)

Output valid JSON with entities and facts arrays. The speaker is always the subject of facts."""

    def extract(self, text: str, speaker_id: str = "user") -> RawFactSet:
        """Extract facts from text.

        Args:
            text: Input text from speaker
            speaker_id: ID of the speaker

        Returns:
            RawFactSet with extracted facts and entities
        """
        prompt = f"""<|im_start|>system
{self.system_prompt}<|im_end|>
<|im_start|>user
Extract all facts about the speaker from this statement:

"{text}"<|im_end|>
<|im_start|>assistant
"""

        # Generate response
        logger.info("Running Stage 1 inference...")
        sampler = make_sampler(temp=0.1)
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=1024,
            sampler=sampler,
            verbose=False,
        )

        # Parse JSON response
        try:
            response = _extract_json_from_markdown(response)
            output = json.loads(response)

            # Convert to schema objects
            referenced_entities = [
                ReferencedEntity(
                    entity_id=e.get("entity_id", f"e_{uuid4().hex[:8]}"),
                    mention=e["mention"],
                    inferred_type=e["inferred_type"],
                    confidence=e.get("confidence", 0.9),
                )
                for e in output.get("entities", [])
            ]

            facts = [
                Fact(
                    fact_id=f.get("fact_id", f"f_{uuid4().hex[:8]}"),
                    fact_domain=f["fact_domain"],
                    surface_form=f["surface_form"],
                    subject=f.get("subject", "speaker"),
                    relation_type=f["relation_type"],
                    object_entities=f.get("object_entities", []),
                    confidence=f.get("confidence", 0.9),
                )
                for f in output.get("facts", [])
            ]

            return RawFactSet(
                fragment_id=f"frag_{uuid4().hex[:8]}",
                speaker_id=speaker_id,
                referenced_entities=referenced_entities,
                facts=facts,
            )

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error(f"Failed to parse Stage 1 output: {e}")
            logger.error(f"Raw output: {response}")
            # Return empty result on parse failure
            return RawFactSet(
                fragment_id=f"frag_{uuid4().hex[:8]}",
                speaker_id=speaker_id,
                referenced_entities=[],
                facts=[],
            )


class Stage2Inference:
    """Stage 2: Normalize facts to ontology using MLX LoRA model."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path: Path = Path("models/stage2/adapters"),
    ):
        """Initialize Stage 2 inference.

        Args:
            model_path: Base model path
            adapter_path: Path to trained LoRA adapters
        """
        logger.info(f"Loading Stage 2 model: {model_path}")
        logger.info(f"Loading adapters from: {adapter_path}")

        self.model, self.tokenizer = load(
            model_path,
            adapter_path=str(adapter_path),
        )

        self.system_prompt = """You are an ontology normalization assistant. Given raw extracted facts, transform them into valid JSON-LD conforming to Schema.org Person vocabulary.

Map fact domains to Schema.org properties:
- identity.core -> schema:name, schema:birthDate, schema:gender
- relationships.family -> schema:spouse, schema:children, schema:parent
- professional.employment -> schema:worksFor, schema:jobTitle
- living.residence -> schema:homeLocation, schema:address
- education.formal -> schema:alumniOf, schema:hasCredential
- possessions.pets -> custom:hasPet (extended vocabulary)

Output valid JSON-LD with @context, @type, and properties."""

    def normalize(self, raw_facts: RawFactSet) -> OntologyFactSet:
        """Normalize raw facts to ontology.

        Args:
            raw_facts: RawFactSet from Stage 1

        Returns:
            OntologyFactSet with normalized facts
        """
        raw_facts_dict: dict[str, Any] = {
            "entities": [e.model_dump() for e in raw_facts.referenced_entities],
            "facts": [f.model_dump() for f in raw_facts.facts],
        }

        # Build prompt
        prompt = f"""<|im_start|>system
{self.system_prompt}<|im_end|>
<|im_start|>user
Convert these extracted facts to JSON-LD:

{json.dumps(raw_facts_dict, indent=2)}<|im_end|>
<|im_start|>assistant
"""

        # Generate response
        logger.info("Running Stage 2 inference...")
        sampler = make_sampler(temp=0.1)
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=2048,
            sampler=sampler,
            verbose=False,
        )

        # Parse JSON-LD response
        try:
            response = _extract_json_from_markdown(response)

            # For now, create a simple OntologyFactSet
            # In production, we'd parse the full JSON-LD
            speaker_entity = EntityReference(
                entity_uuid=f"person_{raw_facts.speaker_id}",
                type="schema:Person",
            )

            # Create normalized entities
            normalized_entities = [
                NormalizedEntity(
                    entity_uuid=f"ent_{e.entity_id}",
                    source_entity_id=e.entity_id,
                    canonical_name=e.mention,
                    ontology_type=e.inferred_type,
                    properties={},
                )
                for e in raw_facts.referenced_entities
            ]

            # Create ontology facts from raw facts
            ontology_facts = [
                OntologyFact(
                    fact_uuid=f"ont_{f.fact_id}",
                    source_fact_ids=[f.fact_id],
                    fact_domain=f.fact_domain,
                    subject=speaker_entity,
                    predicate=Predicate(
                        uri=f"http://example.org/{f.relation_type}",
                        label=f.relation_type,
                    ),
                    object={
                        "type": "relation",
                        "entities": f.object_entities,
                    },
                    confidence=f.confidence,
                    provenance=Provenance(
                        extracted_from=[f.fact_id],
                        transformation="fact_normalization",
                    ),
                )
                for f in raw_facts.facts
            ]

            return OntologyFactSet(
                fragment_id=raw_facts.fragment_id,
                speaker_id=raw_facts.speaker_id,
                speaker_entity=speaker_entity,
                referenced_entities=normalized_entities,
                ontology_facts=ontology_facts,
            )

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error(f"Failed to parse Stage 2 output: {e}")
            logger.error(f"Raw output: {response}")
            # Return empty result
            return OntologyFactSet(
                fragment_id=raw_facts.fragment_id,
                speaker_id=raw_facts.speaker_id,
                speaker_entity=EntityReference(
                    entity_uuid=f"person_{raw_facts.speaker_id}",
                    type="schema:Person",
                ),
                referenced_entities=[],
                ontology_facts=[],
            )


class Stage3Inference:
    """Stage 3: Resolve entities and integrate knowledge using MLX LoRA model."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path: Path = Path("models/stage3/adapters"),
    ):
        """Initialize Stage 3 inference.

        Args:
            model_path: Base model path
            adapter_path: Path to trained LoRA adapters
        """
        logger.info(f"Loading Stage 3 model: {model_path}")
        logger.info(f"Loading adapters from: {adapter_path}")

        self.model, self.tokenizer = load(
            model_path,
            adapter_path=str(adapter_path),
        )

        self.system_prompt = """You are an entity resolution assistant. Given two entity mentions with their contexts, determine if they refer to the same real-world entity.

Consider:
- Name similarity and variations
- Contextual clues (relationships, locations, timeframes)
- Type compatibility

Output: {"match": true/false, "confidence": 0.0-1.0, "reason": "explanation"}"""

    def check_entity_match(
        self,
        entity1: dict[str, Any],
        entity2: dict[str, Any],
    ) -> EntityMatchResult:
        """Check if two entities match.

        Args:
            entity1: First entity with mention, type, context
            entity2: Second entity with mention, type, context

        Returns:
            EntityMatchResult with match, confidence, reason
        """
        prompt = f"""<|im_start|>system
{self.system_prompt}<|im_end|>
<|im_start|>user
Do these two entities refer to the same person/thing?

Entity 1: {json.dumps(entity1, indent=2)}

Entity 2: {json.dumps(entity2, indent=2)}<|im_end|>
<|im_start|>assistant
"""

        sampler = make_sampler(temp=0.1)
        response = generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=256,
            sampler=sampler,
            verbose=False,
        )

        try:
            response = _extract_json_from_markdown(response)
            result = json.loads(response)
            # TypedDict ensures the return value has the correct structure
            return EntityMatchResult(
                match=result.get("match", False),
                confidence=result.get("confidence", 0.5),
                reason=result.get("reason", "Unknown"),
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error(f"Failed to parse Stage 3 output: {e}")
            return EntityMatchResult(match=False, confidence=0.5, reason="Parse error")


class AwenPipeline:
    """End-to-end Awen pipeline integrating all three stages."""

    def __init__(
        self,
        stage1_adapter: Path = Path("models/stage1/adapters"),
        stage2_adapter: Path = Path("models/stage2/adapters"),
        stage3_adapter: Path = Path("models/stage3/adapters"),
    ):
        """Initialize full pipeline.

        Args:
            stage1_adapter: Stage 1 LoRA adapter path
            stage2_adapter: Stage 2 LoRA adapter path
            stage3_adapter: Stage 3 LoRA adapter path
        """
        self.stage1 = Stage1Inference(adapter_path=stage1_adapter)
        self.stage2 = Stage2Inference(adapter_path=stage2_adapter)
        self.stage3 = Stage3Inference(adapter_path=stage3_adapter)

        # Accumulated knowledge
        self.knowledge_graph = IntegratedKnowledgeGraph(
            speaker_id="user",
            speaker_entity_uuid="person_user",
            entities=[],
            facts=[],
        )

    def process_statement(self, text: str, speaker_id: str = "user") -> dict[str, Any]:
        """Process a single statement through all stages.

        Args:
            text: Input text from speaker
            speaker_id: Speaker ID

        Returns:
            Dict with stage outputs and integrated knowledge
        """
        # Stage 1: Extract facts
        logger.info(f"Processing: '{text}'")
        raw_facts = self.stage1.extract(text, speaker_id)
        logger.info(
            f"Stage 1: Extracted {len(raw_facts.facts)} facts, {len(raw_facts.referenced_entities)} entities"
        )

        # Stage 2: Normalize to ontology
        ontology_facts = self.stage2.normalize(raw_facts)
        logger.info(f"Stage 2: Normalized to {len(ontology_facts.ontology_facts)} ontology facts")

        # Stage 3: Integrate into knowledge graph
        self._integrate_facts(ontology_facts)

        return {
            "raw_facts": raw_facts,
            "ontology_facts": ontology_facts,
            "knowledge_graph": self.knowledge_graph,
        }

    def _integrate_facts(self, ontology_facts: OntologyFactSet) -> None:
        """Integrate new facts into knowledge graph using entity resolution.

        Args:
            ontology_facts: Normalized facts from Stage 2
        """
        # Add new entities, checking for matches with existing ones
        for new_entity in ontology_facts.referenced_entities:
            # Check if this entity matches any existing entity
            matched = False
            for existing_entity in self.knowledge_graph.entities:
                # Build entity representations for comparison
                entity1 = {
                    "mention": existing_entity.canonical_name,
                    "type": existing_entity.entity_type,
                    "context": f"Known entity with {len(existing_entity.aliases)} aliases",
                }
                entity2 = {
                    "mention": new_entity.canonical_name,
                    "type": new_entity.ontology_type,
                    "context": f"New entity from fragment {ontology_facts.fragment_id}",
                }

                # Use Stage 3 model to check if they match
                match_result = self.stage3.check_entity_match(entity1, entity2)

                if match_result.get("match", False) and match_result.get("confidence", 0) > 0.7:
                    # Merge entities
                    logger.info(
                        f"Merging entity '{new_entity.canonical_name}' with '{existing_entity.canonical_name}'"
                    )
                    if new_entity.canonical_name not in existing_entity.aliases:
                        existing_entity.aliases.append(new_entity.canonical_name)
                    existing_entity.source_entity_ids.append(new_entity.source_entity_id)
                    matched = True
                    break

            if not matched:
                # Add as new entity
                merged_entity = MergedEntity(
                    entity_uuid=new_entity.entity_uuid,
                    canonical_name=new_entity.canonical_name,
                    entity_type=new_entity.ontology_type,
                    properties=new_entity.properties,
                    aliases=[],
                    source_entity_ids=[new_entity.source_entity_id],
                    confidence=0.95,
                )
                self.knowledge_graph.entities.append(merged_entity)
                logger.info(f"Added new entity: {new_entity.canonical_name}")

        # Add facts to knowledge graph
        for ont_fact in ontology_facts.ontology_facts:
            integrated_fact = IntegratedFact(
                fact_uuid=ont_fact.fact_uuid,
                subject_uuid=ont_fact.subject.entity_uuid,
                predicate_uri=ont_fact.predicate.uri,
                predicate_label=ont_fact.predicate.label,
                object=ont_fact.object,
                confidence=ont_fact.confidence,
                source_fact_ids=ont_fact.source_fact_ids,
                source_fragments=[ontology_facts.fragment_id],
            )
            self.knowledge_graph.facts.append(integrated_fact)

        # Track source fragment
        if ontology_facts.fragment_id not in self.knowledge_graph.source_fragments:
            self.knowledge_graph.source_fragments.append(ontology_facts.fragment_id)
