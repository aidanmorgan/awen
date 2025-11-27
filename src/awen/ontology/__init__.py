"""Ontology definitions and mappings."""

from .mappings import (
    DOMAIN_TO_NAMESPACE,
    RELATION_TO_PROPERTY,
    get_ontology_namespace,
    get_property_for_domain_and_relation,
    map_relation_to_property,
    validate_property_uri,
)
from .vocabularies import (
    ALL_PROPERTIES,
    CUSTOM_NS,
    CUSTOM_PROPERTIES,
    FOAF_NS,
    FOAF_PROPERTIES,
    SCHEMA_NS,
    SCHEMA_PERSON_PROPERTIES,
    OntologyProperty,
    get_properties_by_vocabulary,
    get_property_by_label,
    get_property_by_uri,
)

__all__ = [
    # Vocabularies
    "OntologyProperty",
    "SCHEMA_NS",
    "FOAF_NS",
    "CUSTOM_NS",
    "SCHEMA_PERSON_PROPERTIES",
    "FOAF_PROPERTIES",
    "CUSTOM_PROPERTIES",
    "ALL_PROPERTIES",
    "get_property_by_label",
    "get_property_by_uri",
    "get_properties_by_vocabulary",
    # Mappings
    "DOMAIN_TO_NAMESPACE",
    "RELATION_TO_PROPERTY",
    "get_ontology_namespace",
    "map_relation_to_property",
    "validate_property_uri",
    "get_property_for_domain_and_relation",
]
