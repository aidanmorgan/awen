"""Stage-specific training data generators.

Each stage model requires different training data:
- Stage 1: Text → Fact extraction (input: conversation, output: entities + facts)
- Stage 2: Facts → JSON-LD (input: raw facts, output: Schema.org JSON-LD)
- Stage 3: Entity pairs → Match decision (input: two entities with context, output: same/different)

This module provides generators for each stage that produce high-quality
training data representative of real-world scenarios.
"""

import json
import logging
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from .llm_fragment_generator import (
    DOMAIN_DESCRIPTIONS,
    HIERARCHICAL_DOMAINS,
    GenerationConfig,
    Persona,
    generate_random_persona,
)

logger = logging.getLogger(__name__)

# ============================================================================
# Stage 2: Ontology Normalization Training Data
# ============================================================================

STAGE2_SYSTEM_PROMPT = """You are a training data generator for an ontology normalization system.

Your task is to generate training examples that map raw extracted facts to valid JSON-LD
conforming to Schema.org vocabulary.

For each example, you will:
1. Generate a set of raw extracted facts (simulating Stage 1 output)
2. Generate the correct JSON-LD representation using Schema.org

SCHEMA.ORG PROPERTY MAPPINGS:
- Identity: schema:name, schema:alternateName, schema:birthDate, schema:gender
- Relationships: schema:spouse, schema:children, schema:parent, schema:knows, schema:sibling
- Professional: schema:worksFor, schema:jobTitle, schema:hasOccupation, schema:colleague
- Education: schema:alumniOf, schema:hasCredential, schema:knowsAbout
- Location: schema:homeLocation, schema:workLocation, schema:address
- Contact: schema:email, schema:telephone
- Personal: schema:height, schema:weight, schema:nationality

For properties not in Schema.org, use custom namespace "awen:" (e.g., awen:hasPet, awen:hasHobby)

OUTPUT FORMAT:
Return a JSON object with an "examples" array where each example has:
{
  "examples": [
    {
      "raw_facts": {
        "entities": [...],
        "facts": [...]
      },
      "jsonld": {
        "@context": {...},
        "@type": "Person",
        "@id": "...",
        ...properties...
      }
    }
  ]
}

The JSON-LD must:
- Have valid @context including schema.org and awen namespace
- Use @type: "Person" for the speaker
- Map each fact to appropriate Schema.org property
- Use nested objects for complex properties (e.g., {"@type": "Organization", "name": "..."})
- Include proper typing for all referenced entities
"""


def build_stage2_prompt(domain: str, count: int, persona: Persona) -> str:
    """Build prompt for Stage 2 training data generation."""
    domain_desc = DOMAIN_DESCRIPTIONS.get(domain, domain)

    return f"""Generate {count} training examples for ontology normalization in the domain: {domain} ({domain_desc}).

PERSONA CONTEXT: Generate facts as if extracted from statements by {persona.to_prompt_context()}.

For each example:
1. Create realistic raw_facts with 2-5 facts and their entities
2. Create the corresponding JSON-LD with proper Schema.org mappings

The raw_facts should represent what a fact extraction model would output.
The JSON-LD should be the ground truth normalization.

Example for relationships.family domain:
{{
  "raw_facts": {{
    "entities": [
      {{"entity_id": "e1", "mention": "Sofia", "inferred_type": "Person/Spouse"}},
      {{"entity_id": "e2", "mention": "Maya", "inferred_type": "Person/Child"}}
    ],
    "facts": [
      {{"fact_domain": "relationships.family", "relation_type": "has_spouse", "surface_form": "Speaker is married to Sofia", "object_entities": ["e1"]}},
      {{"fact_domain": "relationships.family", "relation_type": "has_child", "surface_form": "Speaker has a daughter named Maya", "object_entities": ["e2"]}}
    ]
  }},
  "jsonld": {{
    "@context": {{
      "@vocab": "https://schema.org/",
      "awen": "https://awen.ai/ontology/"
    }},
    "@type": "Person",
    "@id": "awen:speaker",
    "spouse": {{"@type": "Person", "name": "Sofia"}},
    "children": [{{"@type": "Person", "name": "Maya"}}]
  }}
}}

Generate {count} diverse examples with varying complexity. Use culturally diverse names and realistic details:"""


@dataclass
class Stage2Example:
    """Training example for Stage 2 ontology normalization."""

    raw_facts: dict[str, Any]
    jsonld: dict[str, Any]
    domain: str


class Stage2Generator:
    """Generator for Stage 2 (Ontology Normalization) training data.

    Generates pairs of:
    - Input: Raw extracted facts (simulating Stage 1 output)
    - Output: JSON-LD with Schema.org mappings
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4.1-mini",
        config: GenerationConfig | None = None,
    ):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.config = config or GenerationConfig()

    def generate(
        self,
        domain: str,
        count: int = 5,
        persona: Persona | None = None,
    ) -> list[Stage2Example]:
        """Generate Stage 2 training examples."""
        if persona is None:
            persona = generate_random_persona()

        prompt = build_stage2_prompt(domain, count, persona)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": STAGE2_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content
        if not content:
            return []

        return self._parse_response(content, domain)

    def _parse_response(self, content: str, domain: str) -> list[Stage2Example]:
        """Parse LLM response into Stage2Example objects."""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return []

        examples_data = parsed.get("examples", [])
        if isinstance(parsed, list):
            examples_data = parsed

        examples = []
        for ex in examples_data:
            if not isinstance(ex, dict):
                continue

            raw_facts = ex.get("raw_facts", {})
            jsonld = ex.get("jsonld", {})

            if not raw_facts or not jsonld:
                continue

            # Validate JSON-LD structure
            if "@context" not in jsonld or "@type" not in jsonld:
                continue

            examples.append(
                Stage2Example(
                    raw_facts=raw_facts,
                    jsonld=jsonld,
                    domain=domain,
                )
            )

        return examples

    def generate_all_domains(
        self,
        count_per_domain: int = 5,
        show_progress: bool = True,
    ) -> list[Stage2Example]:
        """Generate examples for all domains."""
        all_examples = []

        for i, domain in enumerate(HIERARCHICAL_DOMAINS):
            if show_progress:
                logger.info(f"Stage 2 data for {domain} ({i+1}/{len(HIERARCHICAL_DOMAINS)})...")

            examples = self.generate(domain=domain, count=count_per_domain)
            all_examples.extend(examples)

        return all_examples


# ============================================================================
# Stage 3: Entity Resolution Training Data
# ============================================================================

STAGE3_SYSTEM_PROMPT = """You are a training data generator for an entity resolution system.

Your task is to generate training pairs for determining whether two entity mentions
refer to the same real-world entity.

For entity resolution, we need pairs of entity mentions with:
1. POSITIVE pairs (label=1): Same entity referred to differently
   - Full name vs nickname: "Diego" and "D"
   - Role vs name: "my wife" and "Sarah"
   - Title variations: "Dr. Chen" and "Wei Chen"
   - Pronouns resolved: "she" referring to "Maria"
   - Abbreviations: "MIT" and "Massachusetts Institute of Technology"

2. NEGATIVE pairs (label=0): Different entities
   - Same name, different people: "John (my coworker)" vs "John (my neighbor)"
   - Similar names: "Sarah" vs "Sara"
   - Related but different: "my mother" vs "my grandmother"

Each entity mention must include CONTEXT (the surrounding text where it appeared).
Context is crucial for disambiguation.

OUTPUT FORMAT:
{
  "pairs": [
    {
      "entity1": {
        "mention": "the exact text",
        "type": "Person/Organization/Place/Pet/etc",
        "context": "The full sentence where this mention appeared",
        "canonical_id": "unique_id_for_same_entities"
      },
      "entity2": {
        "mention": "the other mention",
        "type": "Person/Organization/Place/Pet/etc",
        "context": "The sentence where this mention appeared",
        "canonical_id": "unique_id_for_same_entities"
      },
      "label": 1 or 0,
      "resolution_type": "nickname|role|pronoun|title|abbreviation|different_entity",
      "explanation": "Why these are/aren't the same entity"
    }
  ]
}

IMPORTANT:
- For positive pairs, entity1 and entity2 must have the SAME canonical_id
- For negative pairs, they must have DIFFERENT canonical_ids
- Context must be natural conversation snippets
- Include challenging cases that require semantic understanding
- Vary the difficulty: some obvious, some requiring inference
"""


@dataclass
class EntityMention:
    """An entity mention with context."""

    mention: str
    entity_type: str
    context: str
    canonical_id: str  # Same ID = same real-world entity


@dataclass
class Stage3Example:
    """Training example for Stage 3 entity resolution."""

    entity1: EntityMention
    entity2: EntityMention
    label: int  # 1 = same entity, 0 = different
    resolution_type: str
    explanation: str


def build_stage3_prompt(count: int, include_hard_negatives: bool = True) -> str:
    """Build prompt for Stage 3 training data generation."""
    return f"""Generate {count} entity resolution training pairs in JSON format.

REQUIREMENTS:
1. Generate approximately 40% positive pairs (same entity) and 60% negative pairs (different entities)
2. For positive pairs, show diverse reference patterns:
   - Name to nickname: "Diego" ↔ "D"
   - Name to role: "Sarah" ↔ "my wife"
   - Full name to title+name: "Wei Chen" ↔ "Dr. Chen"
   - Different contexts for same person
3. For negative pairs, include challenging cases:
   - Same first name, different people: "John from work" vs "my neighbor John"
   - Similar roles, different people: "my sister" vs "my mother"
   - Ambiguous cases requiring context

4. Use culturally diverse names and realistic conversation contexts
5. Each context should be 10-30 words of natural speech

Generate {count} pairs with good variety and return them as a JSON object:"""


class Stage3Generator:
    """Generator for Stage 3 (Entity Resolution) training data.

    Generates pairs of entity mentions with labels indicating
    whether they refer to the same real-world entity.

    Uses LLM to generate diverse, high-quality entity resolution pairs.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        config: GenerationConfig | None = None,
    ):
        """Initialize Stage 3 generator.

        Args:
            api_key: OpenAI API key (required)
            model: OpenAI model to use (default: gpt-4o-mini)
            config: Generation configuration
        """
        if not api_key:
            raise ValueError("api_key is required for Stage3Generator")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.config = config or GenerationConfig()

    def generate(self, count: int = 20) -> list[Stage3Example]:
        """Generate Stage 3 training examples using LLM."""
        prompt = build_stage3_prompt(count)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens * 2,  # More tokens for pairs
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": STAGE3_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content
        if not content:
            return []

        return self._parse_response(content)

    def _parse_response(self, content: str) -> list[Stage3Example]:
        """Parse LLM response into Stage3Example objects."""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return []

        pairs_data = parsed.get("pairs", [])
        if isinstance(parsed, list):
            pairs_data = parsed

        examples = []
        for pair in pairs_data:
            if not isinstance(pair, dict):
                continue

            e1_data = pair.get("entity1", {})
            e2_data = pair.get("entity2", {})

            if not e1_data or not e2_data:
                continue

            entity1 = EntityMention(
                mention=e1_data.get("mention", ""),
                entity_type=e1_data.get("type", "Unknown"),
                context=e1_data.get("context", ""),
                canonical_id=e1_data.get("canonical_id", ""),
            )

            entity2 = EntityMention(
                mention=e2_data.get("mention", ""),
                entity_type=e2_data.get("type", "Unknown"),
                context=e2_data.get("context", ""),
                canonical_id=e2_data.get("canonical_id", ""),
            )

            # Validate
            if not entity1.mention or not entity2.mention:
                continue
            if not entity1.context or not entity2.context:
                continue

            examples.append(
                Stage3Example(
                    entity1=entity1,
                    entity2=entity2,
                    label=int(pair.get("label", 0)),
                    resolution_type=pair.get("resolution_type", "unknown"),
                    explanation=pair.get("explanation", ""),
                )
            )

        return examples
