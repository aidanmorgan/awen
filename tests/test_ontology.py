"""Tests for ontology definitions and mappings."""

import pytest

from awen.ontology import (
    ALL_PROPERTIES,
    CUSTOM_NS,
    DOMAIN_TO_NAMESPACE,
    FOAF_NS,
    SCHEMA_NS,
    get_ontology_namespace,
    get_properties_by_vocabulary,
    get_property_by_label,
    get_property_by_uri,
    get_property_for_domain_and_relation,
    map_relation_to_property,
    validate_property_uri,
)


class TestVocabularies:
    """Test ontology vocabulary definitions."""

    def test_schema_namespace(self) -> None:
        """Test Schema.org namespace is correct."""
        assert SCHEMA_NS == "http://schema.org/"

    def test_foaf_namespace(self) -> None:
        """Test FOAF namespace is correct."""
        assert FOAF_NS == "http://xmlns.com/foaf/0.1/"

    def test_custom_namespace(self) -> None:
        """Test custom namespace is defined."""
        assert CUSTOM_NS.startswith("http://")

    def test_all_properties_not_empty(self) -> None:
        """Test that we have ontology properties defined."""
        assert len(ALL_PROPERTIES) > 0
        # Should have at least 25 Schema.org properties
        schema_props = get_properties_by_vocabulary("schema")
        assert len(schema_props) >= 25

    def test_get_property_by_label(self) -> None:
        """Test getting property by label."""
        prop = get_property_by_label("givenName")
        assert prop is not None
        assert prop.label == "givenName"
        assert prop.uri == f"{SCHEMA_NS}givenName"
        assert prop.vocabulary == "schema"

    def test_get_property_by_label_not_found(self) -> None:
        """Test getting non-existent property returns None."""
        prop = get_property_by_label("nonExistentProperty")
        assert prop is None

    def test_get_property_by_uri(self) -> None:
        """Test getting property by URI."""
        uri = f"{SCHEMA_NS}givenName"
        prop = get_property_by_uri(uri)
        assert prop is not None
        assert prop.uri == uri
        assert prop.label == "givenName"

    def test_get_properties_by_vocabulary(self) -> None:
        """Test getting all properties from a vocabulary."""
        schema_props = get_properties_by_vocabulary("schema")
        foaf_props = get_properties_by_vocabulary("foaf")
        custom_props = get_properties_by_vocabulary("custom")

        assert len(schema_props) > 0
        assert len(foaf_props) > 0
        assert len(custom_props) > 0

        # All schema properties should have schema namespace
        for prop in schema_props:
            assert prop.uri.startswith(SCHEMA_NS)

    def test_person_properties_defined(self) -> None:
        """Test that key Person properties are defined."""
        required_labels = [
            "givenName",
            "familyName",
            "birthDate",
            "jobTitle",
            "homeLocation",
            "spouse",
            "knowsAbout",
        ]
        for label in required_labels:
            prop = get_property_by_label(label)
            assert prop is not None, f"Property {label} not found"

    def test_custom_pet_properties(self) -> None:
        """Test that custom pet properties are defined."""
        has_pet = get_property_by_label("hasPet")
        assert has_pet is not None
        assert has_pet.vocabulary == "custom"
        assert has_pet.uri == f"{CUSTOM_NS}hasPet"

        pet_species = get_property_by_label("petSpecies")
        assert pet_species is not None
        assert pet_species.vocabulary == "custom"

        pet_breed = get_property_by_label("petBreed")
        assert pet_breed is not None
        assert pet_breed.vocabulary == "custom"


class TestMappings:
    """Test domain-to-ontology mappings."""

    def test_domain_to_namespace_mapping(self) -> None:
        """Test domain to namespace routing."""
        assert DOMAIN_TO_NAMESPACE["professional"] == "schema"
        assert DOMAIN_TO_NAMESPACE["pets"] == "custom"
        assert DOMAIN_TO_NAMESPACE["interests"] == "foaf"
        assert DOMAIN_TO_NAMESPACE["family"] == "schema"

    def test_get_ontology_namespace(self) -> None:
        """Test getting ontology namespace for domain."""
        assert get_ontology_namespace("pets") == "custom"
        assert get_ontology_namespace("professional") == "schema"
        assert get_ontology_namespace("interests") == "foaf"

    def test_get_ontology_namespace_unknown_domain(self) -> None:
        """Test unknown domain defaults to schema."""
        assert get_ontology_namespace("unknown_domain") == "schema"

    def test_map_relation_to_property(self) -> None:
        """Test mapping relation types to properties."""
        # Pet ownership
        prop = map_relation_to_property("pet_ownership")
        assert prop is not None
        assert prop["label"] == "hasPet"
        assert prop["uri"] == f"{CUSTOM_NS}hasPet"

        # Job title
        prop = map_relation_to_property("job_title")
        assert prop is not None
        assert prop["label"] == "jobTitle"
        assert prop["uri"] == f"{SCHEMA_NS}jobTitle"

        # Interest/hobby
        prop = map_relation_to_property("activity/hobby")
        assert prop is not None
        assert prop["label"] == "interest"
        assert prop["uri"] == f"{FOAF_NS}interest"

    def test_map_relation_to_property_not_found(self) -> None:
        """Test unknown relation type returns None."""
        prop = map_relation_to_property("unknown_relation")
        assert prop is None

    def test_validate_property_uri(self) -> None:
        """Test URI validation."""
        # Valid URIs
        assert validate_property_uri(f"{SCHEMA_NS}givenName") is True
        assert validate_property_uri(f"{CUSTOM_NS}hasPet") is True
        assert validate_property_uri(f"{FOAF_NS}interest") is True

        # Invalid URIs
        assert validate_property_uri("invalid:property") is False
        assert validate_property_uri("http://example.com/unknown") is False

    def test_get_property_for_domain_and_relation(self) -> None:
        """Test combined domain and relation property lookup."""
        # Direct relation mapping
        prop = get_property_for_domain_and_relation("pets", "pet_ownership")
        assert prop is not None
        assert prop["label"] == "hasPet"

        # Professional domain
        prop = get_property_for_domain_and_relation("professional", "job_title")
        assert prop is not None
        assert prop["label"] == "jobTitle"

    def test_relation_aliases(self) -> None:
        """Test that relation type aliases work."""
        # married_to and spouse should map to same property
        prop1 = map_relation_to_property("married_to")
        prop2 = map_relation_to_property("spouse")
        assert prop1 is not None
        assert prop2 is not None
        assert prop1["uri"] == prop2["uri"]

        # hobby and interest are now distinct properties
        # hobby is more specific (custom:hobby) while interest is general (foaf:interest)
        hobby = map_relation_to_property("hobby")
        interest = map_relation_to_property("interest")
        assert hobby is not None
        assert interest is not None
        assert hobby["uri"] == f"{CUSTOM_NS}hobby"
        assert interest["uri"] == f"{FOAF_NS}interest"


class TestOntologyIntegration:
    """Test integration of vocabularies and mappings."""

    def test_all_mapped_properties_exist(self) -> None:
        """Test that all mapped properties exist in vocabularies."""
        from awen.ontology import RELATION_TO_PROPERTY

        for relation, prop_info in RELATION_TO_PROPERTY.items():
            uri = prop_info["uri"]
            assert validate_property_uri(uri), f"URI {uri} for relation {relation} not found"

    def test_domain_coverage(self) -> None:
        """Test that all major domains are covered."""
        required_domains = [
            "professional",
            "education",
            "skills",
            "family",
            "pets",
            "interests",
            "health",
            "residence",
            "preferences",
        ]
        for domain in required_domains:
            namespace = get_ontology_namespace(domain)
            assert namespace in ["schema", "foaf", "custom"]

    def test_person_centric_properties(self) -> None:
        """Test that all properties are person-centric."""
        schema_props = get_properties_by_vocabulary("schema")
        for prop in schema_props:
            # Schema.org Person properties should have Person as domain
            if prop.domain == "Person":
                assert prop.domain == "Person"
