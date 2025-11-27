"""Tests for LLM-based fragment generator."""

import json

from awen.data_generation.llm_fragment_generator import (
    DOMAIN_DESCRIPTIONS,
    DOMAIN_WEIGHTS,
    FEW_SHOT_EXAMPLES,
    HIERARCHICAL_DOMAINS,
    NEGATIVE_EXAMPLES,
    PERSONA_COMPONENTS,
    TEMPORAL_WEIGHTS,
    TRAINING_DATA_SYSTEM_PROMPT,
    GenerationConfig,
    Persona,
    TemporalType,
    TrainingExample,
    _parse_training_examples_from_response,
    build_training_data_prompt,
    contains_first_person,
    generate_random_persona,
    get_top_level_domain,
    select_domain,
    select_temporal_type,
    validate_fragment,
)
from awen.schemas import ConversationFragment


class TestPersona:
    """Tests for Persona generation and representation."""

    def test_generate_random_persona(self) -> None:
        """Test random persona generation."""
        persona = generate_random_persona()

        assert isinstance(persona, Persona)
        assert persona.age_range in PERSONA_COMPONENTS["age_ranges"]
        assert persona.occupation in PERSONA_COMPONENTS["occupations"]
        assert persona.life_stage in PERSONA_COMPONENTS["life_stages"]
        assert persona.communication_style in PERSONA_COMPONENTS["communication_styles"]
        assert persona.background in PERSONA_COMPONENTS["backgrounds"]

    def test_persona_to_prompt_context(self) -> None:
        """Test persona prompt context generation."""
        persona = Persona(
            age_range="26-35 year old",
            occupation="software engineer",
            life_stage="mid-career and established in their field",
            communication_style="casual and conversational",
            background="urban upbringing",
        )

        context = persona.to_prompt_context()

        assert "26-35 year old" in context
        assert "software engineer" in context
        assert "mid-career" in context
        assert "casual and conversational" in context
        assert "urban upbringing" in context

    def test_persona_diversity(self) -> None:
        """Test that random personas have diversity."""
        personas = [generate_random_persona() for _ in range(100)]

        # Check for variety in each component
        age_ranges = {p.age_range for p in personas}
        occupations = {p.occupation for p in personas}
        life_stages = {p.life_stage for p in personas}

        assert len(age_ranges) >= 3
        assert len(occupations) >= 5
        assert len(life_stages) >= 5


class TestDomainConfiguration:
    """Tests for domain configuration."""

    def test_hierarchical_domains_count(self) -> None:
        """Test that we have expected number of domains."""
        assert len(HIERARCHICAL_DOMAINS) == 37

    def test_all_domains_have_descriptions(self) -> None:
        """Test that all domains have descriptions."""
        for domain in HIERARCHICAL_DOMAINS:
            assert domain in DOMAIN_DESCRIPTIONS, f"Missing description for {domain}"
            assert len(DOMAIN_DESCRIPTIONS[domain]) > 10

    def test_domains_use_dot_notation(self) -> None:
        """Test that domains use hierarchical dot notation."""
        for domain in HIERARCHICAL_DOMAINS:
            assert "." in domain
            parts = domain.split(".")
            assert len(parts) == 2

    def test_domain_top_levels(self) -> None:
        """Test expected top-level domains exist."""
        top_levels = {d.split(".")[0] for d in HIERARCHICAL_DOMAINS}

        expected = {
            "identity",
            "psychology",
            "physical",
            "relationships",
            "professional",
            "education",
            "living",
            "activities",
            "travel",
            "possessions",
            "worldview",
            "social",
        }

        assert top_levels == expected


class TestFragmentValidation:
    """Tests for fragment validation."""

    def test_validate_valid_fragment(self) -> None:
        """Test validation of valid fragment."""
        fragment = ConversationFragment(
            text="I have two rescue dogs named Navi and Kovu.",
            speaker_id="test",
            context="domain:possessions.pets",
        )

        assert validate_fragment(fragment) is True

    def test_validate_missing_first_person(self) -> None:
        """Test validation rejects non-first-person."""
        fragment = ConversationFragment(
            text="The dog is brown and fluffy.",
            speaker_id="test",
            context="domain:possessions.pets",
        )

        assert validate_fragment(fragment) is False

    def test_validate_too_short(self) -> None:
        """Test validation rejects too short fragments."""
        fragment = ConversationFragment(
            text="I am.",
            speaker_id="test",
            context="domain:identity.core",
        )

        assert validate_fragment(fragment) is False

    def test_validate_question(self) -> None:
        """Test validation rejects questions."""
        fragment = ConversationFragment(
            text="Do I have any pets at home?",
            speaker_id="test",
            context="domain:possessions.pets",
        )

        assert validate_fragment(fragment) is False


class TestTemporalTypes:
    """Tests for temporal type handling."""

    def test_temporal_type_enum_values(self) -> None:
        """Test temporal type enum values."""
        assert TemporalType.CURRENT.value == "current"
        assert TemporalType.HISTORICAL.value == "historical"
        assert TemporalType.RECURRING.value == "recurring"
        assert TemporalType.FUTURE.value == "future"

    def test_temporal_types_in_prompt(self) -> None:
        """Test temporal types affect prompt."""
        persona = generate_random_persona()

        current_prompt = build_training_data_prompt(
            domain="living.residence",
            count=5,
            persona=persona,
            temporal_type=TemporalType.CURRENT,
        )

        historical_prompt = build_training_data_prompt(
            domain="living.residence",
            count=5,
            persona=persona,
            temporal_type=TemporalType.HISTORICAL,
        )

        # Prompts should be different
        assert current_prompt != historical_prompt
        assert "present tense" in current_prompt.lower() or "current" in current_prompt.lower()
        assert "past tense" in historical_prompt.lower() or "history" in historical_prompt.lower()


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_select_domain(self) -> None:
        """Test domain selection with weights."""
        domains = [select_domain() for _ in range(1000)]

        for domain in domains:
            assert domain in DOMAIN_WEIGHTS

        unique_domains = set(domains)
        assert len(unique_domains) >= 10

    def test_select_temporal_type(self) -> None:
        """Test temporal type selection with weights."""
        types = [select_temporal_type() for _ in range(1000)]

        for t in types:
            assert isinstance(t, TemporalType)

        unique_types = set(types)
        assert len(unique_types) >= 3

    def test_get_top_level_domain(self) -> None:
        """Test extracting top-level domain from hierarchical domain."""
        assert get_top_level_domain("identity.core") == "identity"
        assert get_top_level_domain("professional.employment") == "professional"
        assert get_top_level_domain("relationships.family") == "relationships"
        assert get_top_level_domain("physical.health") == "physical"
        assert get_top_level_domain("simple") == "simple"

    def test_contains_first_person(self) -> None:
        """Test first-person detection."""
        assert contains_first_person("I have two dogs")
        assert contains_first_person("My name is John")
        assert contains_first_person("We live in Oakland")
        assert contains_first_person("I'm a software engineer")

        assert not contains_first_person("Dogs are mammals")
        assert not contains_first_person("React is a library")

    def test_domain_weights_sum_to_one(self) -> None:
        """Test that domain weights approximately sum to 1.0."""
        total = sum(DOMAIN_WEIGHTS.values())
        assert 0.99 <= total <= 1.01, f"Weights sum to {total}, expected ~1.0"

    def test_temporal_weights_sum_to_one(self) -> None:
        """Test that temporal weights sum to 1.0."""
        total = sum(TEMPORAL_WEIGHTS.values())
        assert total == 1.0

    def test_hierarchical_domains_have_dot_notation(self) -> None:
        """Test that all domains use hierarchical dot notation."""
        for domain in HIERARCHICAL_DOMAINS:
            assert "." in domain, f"Domain {domain} should use dot notation"
            parts = domain.split(".")
            assert len(parts) == 2, f"Domain {domain} should have exactly 2 levels"

    def test_all_domains_in_weights(self) -> None:
        """Test that all hierarchical domains have weights."""
        for domain in HIERARCHICAL_DOMAINS:
            assert domain in DOMAIN_WEIGHTS, f"Missing weight for {domain}"

    def test_all_domains_have_descriptions(self) -> None:
        """Test that all domains have descriptions."""
        for domain in HIERARCHICAL_DOMAINS:
            assert domain in DOMAIN_DESCRIPTIONS, f"Missing description for {domain}"


class TestFewShotExamples:
    """Tests for few-shot examples."""

    def test_all_domains_have_examples(self) -> None:
        """Test that all domains have few-shot examples."""
        for domain in HIERARCHICAL_DOMAINS:
            assert domain in FEW_SHOT_EXAMPLES, f"Missing examples for {domain}"
            assert len(FEW_SHOT_EXAMPLES[domain]) >= 2, f"Need at least 2 examples for {domain}"

    def test_examples_are_first_person(self) -> None:
        """Test that all examples use first-person."""
        for domain, examples in FEW_SHOT_EXAMPLES.items():
            for example in examples:
                assert contains_first_person(example), f"Example not first-person in {domain}: {example}"

    def test_examples_are_reasonable_length(self) -> None:
        """Test that examples are reasonable length."""
        for domain, examples in FEW_SHOT_EXAMPLES.items():
            for example in examples:
                assert 10 <= len(example) <= 200, f"Example wrong length in {domain}: {example}"

    def test_examples_not_questions(self) -> None:
        """Test that examples are statements, not questions."""
        for domain, examples in FEW_SHOT_EXAMPLES.items():
            for example in examples:
                assert "?" not in example, f"Example is a question in {domain}: {example}"

    def test_examples_in_training_prompt(self) -> None:
        """Test that examples appear in generated prompt."""
        persona = generate_random_persona()
        prompt = build_training_data_prompt("identity.core", 5, persona)

        assert "EXAMPLES OF GOOD STATEMENTS" in prompt
        assert "I go by Priya" in prompt


class TestNegativeExamples:
    """Tests for negative examples."""

    def test_negative_examples_structure(self) -> None:
        """Test that negative examples have required structure."""
        assert len(NEGATIVE_EXAMPLES) >= 5

        for example in NEGATIVE_EXAMPLES:
            assert "bad" in example, "Missing 'bad' key in negative example"
            assert "reason" in example, "Missing 'reason' key in negative example"
            assert len(example["bad"]) > 0
            assert len(example["reason"]) > 0


class TestGenerationConfig:
    """Tests for GenerationConfig class."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = GenerationConfig()

        assert config.count_per_request == 10
        assert config.temperature == 0.9
        assert config.max_tokens == 2000
        assert config.validate_output is True

    def test_custom_config(self) -> None:
        """Test custom configuration values."""
        config = GenerationConfig(
            count_per_request=20,
            temperature=0.7,
            max_tokens=4000,
            validate_output=False,
        )

        assert config.count_per_request == 20
        assert config.temperature == 0.7
        assert config.max_tokens == 4000
        assert config.validate_output is False


class TestTrainingExample:
    """Tests for TrainingExample class."""

    def test_training_example_structure(self) -> None:
        """Test TrainingExample holds fragment and expected output."""
        from awen.schemas import ConversationFragment, RawFactSet

        fragment = ConversationFragment(
            text="My name is John.",
            speaker_id="test",
            context="domain:identity.core",
        )
        expected = RawFactSet(
            fragment_id=fragment.fragment_id,
            speaker_id="test",
            facts=[],
        )
        example = TrainingExample(fragment=fragment, expected_output=expected)

        assert example.fragment.text == "My name is John."
        assert example.expected_output.speaker_id == "test"


class TestTrainingDataPrompt:
    """Tests for training data prompt generation."""

    def test_build_training_data_prompt_basic(self) -> None:
        """Test training data prompt includes required elements."""
        persona = generate_random_persona()
        prompt = build_training_data_prompt(
            domain="identity.core",
            count=5,
            persona=persona,
        )

        assert "5" in prompt
        assert "identity.core" in prompt
        assert "training examples" in prompt.lower()
        assert "entities" in prompt.lower()
        assert "facts" in prompt.lower()

    def test_training_data_system_prompt_structure(self) -> None:
        """Test training data system prompt has required sections."""
        assert "entities" in TRAINING_DATA_SYSTEM_PROMPT.lower()
        assert "facts" in TRAINING_DATA_SYSTEM_PROMPT.lower()
        assert "relation" in TRAINING_DATA_SYSTEM_PROMPT.lower()
        assert "temporal" in TRAINING_DATA_SYSTEM_PROMPT.lower()
        assert "OUTPUT FORMAT" in TRAINING_DATA_SYSTEM_PROMPT


class TestParseTrainingExamples:
    """Tests for parsing training examples from API response."""

    def test_parse_valid_response(self) -> None:
        """Test parsing a valid training data response."""
        response = json.dumps({
            "examples": [
                {
                    "statement": "My name is Priya and I'm 28 years old.",
                    "entities": [
                        {"id": "e1", "mention": "Priya", "type": "Person/Name"}
                    ],
                    "facts": [
                        {
                            "domain": "identity.core",
                            "relation": "has_name",
                            "surface": "Speaker's name is Priya",
                            "entities": ["e1"],
                            "temporal": "current",
                            "confidence": 0.95,
                        },
                        {
                            "domain": "identity.core",
                            "relation": "has_age",
                            "surface": "Speaker is 28 years old",
                            "entities": [],
                            "temporal": "current",
                            "confidence": 0.95,
                        },
                    ],
                }
            ]
        })

        examples = _parse_training_examples_from_response(response, "identity.core")

        assert len(examples) == 1
        assert examples[0].fragment.text == "My name is Priya and I'm 28 years old."
        assert len(examples[0].expected_output.referenced_entities) == 1
        assert len(examples[0].expected_output.facts) == 2

    def test_parse_empty_response(self) -> None:
        """Test parsing empty response."""
        examples = _parse_training_examples_from_response("", "identity.core")
        assert len(examples) == 0

    def test_parse_invalid_json(self) -> None:
        """Test parsing invalid JSON returns empty list."""
        examples = _parse_training_examples_from_response("not valid json", "identity.core")
        assert len(examples) == 0

    def test_parse_multiple_examples(self) -> None:
        """Test parsing multiple training examples."""
        response = json.dumps({
            "examples": [
                {
                    "statement": "I'm John.",
                    "entities": [{"id": "e1", "mention": "John", "type": "Person/Name"}],
                    "facts": [{"domain": "identity.core", "relation": "has_name", "surface": "Name is John", "entities": ["e1"]}],
                },
                {
                    "statement": "I live in Boston.",
                    "entities": [{"id": "e1", "mention": "Boston", "type": "Place/City"}],
                    "facts": [{"domain": "living.residence", "relation": "lives_in", "surface": "Lives in Boston", "entities": ["e1"]}],
                },
            ]
        })

        examples = _parse_training_examples_from_response(response, "identity.core")
        assert len(examples) == 2
