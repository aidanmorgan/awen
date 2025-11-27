"""LLM-based synthetic data generation using OpenAI Batch API.

This module implements state-of-the-art techniques for generating diverse,
high-quality synthetic conversation fragments using persona-driven synthesis
and the OpenAI Batch API for cost-effective processing.
"""

import json
import logging
import random
from dataclasses import dataclass
from enum import Enum

from dotenv import load_dotenv
from openai import OpenAI

from ..schemas import ConversationFragment, Fact, RawFactSet, ReferencedEntity, TemporalMarker

load_dotenv()

logger = logging.getLogger(__name__)

HIERARCHICAL_DOMAINS = [
    "identity.core",
    "identity.cultural",
    "identity.legal",
    "psychology.personality",
    "psychology.cognition",
    "psychology.emotional",
    "physical.appearance",
    "physical.health",
    "physical.wellness",
    "physical.accessibility",
    "relationships.family",
    "relationships.romantic",
    "relationships.social",
    "professional.employment",
    "professional.career",
    "professional.expertise",
    "professional.financial",
    "education.formal",
    "education.informal",
    "living.residence",
    "living.history",
    "living.environment",
    "activities.hobbies",
    "activities.fitness",
    "activities.creative",
    "activities.entertainment",
    "travel.history",
    "travel.aspirations",
    "possessions.vehicles",
    "possessions.pets",
    "possessions.property",
    "worldview.beliefs",
    "worldview.values",
    "worldview.political",
    "social.community",
    "social.digital",
    "social.communication",
]

DOMAIN_DESCRIPTIONS = {
    "identity.core": "basic identity info like name, age, pronouns, nicknames",
    "identity.cultural": "ethnicity, heritage, cultural background, traditions",
    "identity.legal": "citizenship, visa status, military service, legal status",
    "psychology.personality": "personality traits, MBTI type, introversion/extroversion",
    "psychology.cognition": "learning style, neurodivergence, cognitive traits",
    "psychology.emotional": "fears, coping methods, emotional patterns, mental health",
    "physical.appearance": "height, eye/hair color, distinguishing features",
    "physical.health": "allergies, medical conditions, medications, health management",
    "physical.wellness": "diet, sleep, exercise habits, supplements",
    "physical.accessibility": "mobility aids, disabilities, accommodations needed",
    "relationships.family": "spouse, children, parents, siblings, extended family",
    "relationships.romantic": "dating status, partner, relationship history",
    "relationships.social": "friends, social circles, how they met people",
    "professional.employment": "current job, role, company, work style",
    "professional.career": "career history, industry, past roles, founded companies",
    "professional.expertise": "skills, certifications, areas of expertise",
    "professional.financial": "savings goals, investments, debt, budgeting",
    "education.formal": "degrees, institutions, majors, graduation years",
    "education.informal": "online courses, self-taught skills, workshops",
    "living.residence": "current home, location, living situation",
    "living.history": "places lived, relocations, moving history",
    "living.environment": "neighborhood type, commute, environment preferences",
    "activities.hobbies": "hobbies, collections, leisure activities",
    "activities.fitness": "sports, gym, running, training goals",
    "activities.creative": "art, music, writing, crafts",
    "activities.entertainment": "books, shows, podcasts, games",
    "travel.history": "past trips, favorite destinations, travel experiences",
    "travel.aspirations": "bucket list destinations, planned trips",
    "possessions.vehicles": "cars, bikes, transportation modes",
    "possessions.pets": "pets, their names, ages, breeds",
    "possessions.property": "real estate, valuables, collections",
    "worldview.beliefs": "religion, spirituality, faith practices",
    "worldview.values": "core values, guiding principles, priorities",
    "worldview.political": "political orientation, causes, activism",
    "social.community": "organizations, clubs, volunteer work",
    "social.digital": "social media, online presence, platforms",
    "social.communication": "communication preferences, style",
}

FEW_SHOT_EXAMPLES = {
    "identity.core": [
        "I go by Priya, but my full name is Priyanka.",
        "I'm 34 and honestly still getting used to being in my mid-thirties.",
        "Most people call me AJ, short for Alejandro Junior.",
        "I'm Tomoko, 28 years old, and I use she/her pronouns.",
    ],
    "identity.cultural": [
        "My family is Chinese-Malaysian, so I grew up speaking Hokkien at home.",
        "I'm second-generation Mexican American, born and raised in El Paso.",
        "We celebrate Diwali every year with my grandmother's traditional sweets.",
        "I'm half Japanese and half Brazilian, so I grew up bilingual speaking Portuguese and Japanese at home in São Paulo.",
    ],
    "identity.legal": [
        "I got my US citizenship last March after living here for twelve years.",
        "I served four years in the Navy as a hospital corpsman.",
        "I'm currently on an H1B visa through my employer.",
        "I did six years in the Army as a medic, stationed in Germany for most of it, and got my citizenship through military service.",
    ],
    "psychology.personality": [
        "I'm pretty introverted and need a lot of alone time to recharge.",
        "People usually describe me as the organized one in the group.",
        "I tested as an ENFP, which honestly explains a lot about me.",
    ],
    "psychology.cognition": [
        "I have ADHD, so I use a lot of timers and lists to stay on track.",
        "I'm dyslexic, which is why I prefer audiobooks over reading.",
        "I learn best when I can actually do something hands-on rather than just watching.",
    ],
    "psychology.emotional": [
        "I've been working with a therapist on my anxiety for about two years now.",
        "I cope with stress by going for long walks, usually around the lake.",
        "I have a real fear of public speaking, even in small meetings.",
    ],
    "physical.appearance": [
        "I'm about 5'6\" with curly brown hair that I usually keep short.",
        "I've had the same scar on my left knee since I was eight.",
        "I've been wearing glasses since middle school, thick frames now.",
    ],
    "physical.health": [
        "I'm allergic to tree nuts, so I always have to check labels carefully.",
        "I take levothyroxine every morning for my thyroid condition.",
        "I have asthma and keep an inhaler with me just in case.",
    ],
    "physical.wellness": [
        "I've been vegetarian for about six years now.",
        "I try to get at least seven hours of sleep, though it doesn't always happen.",
        "I take vitamin D supplements since I work indoors all day.",
    ],
    "physical.accessibility": [
        "I use a wheelchair most of the time because of my spinal cord injury.",
        "I'm hard of hearing in my left ear and wear a hearing aid.",
        "I need captions on videos because I'm deaf in both ears.",
    ],
    "relationships.family": [
        "My wife Sofia and I have been married for eight years this June.",
        "I have two kids, Maya who's seven and Daniel who just turned four.",
        "My mom lives about twenty minutes away, so I see her most weekends.",
        "My husband Raj and I got married in 2018, and we have three kids: Anika who's six, Dev who's four, and baby Meera who just turned one.",
    ],
    "relationships.romantic": [
        "I've been dating my partner Kenji for almost three years now.",
        "I'm currently single and honestly pretty happy about it.",
        "We got engaged last fall during a trip to Vancouver.",
        "I met my girlfriend Fatima on a dating app two years ago, and we moved in together last spring.",
    ],
    "relationships.social": [
        "My best friend Marcus and I have known each other since college.",
        "I have a close group of about five friends from my old job.",
        "I met most of my friends through our weekly board game nights.",
        "My closest friends are Yuki and Hassan, we all met at a pottery class three years ago and now we hang out almost every weekend.",
    ],
    "professional.employment": [
        "I work as a pediatric nurse at Children's Hospital Oakland.",
        "I'm a senior software engineer at a fintech startup downtown.",
        "I've been teaching third grade at Riverside Elementary for six years.",
        "I'm a product manager at Shopify, working remotely from Lisbon, been in the role for about two years now.",
    ],
    "professional.career": [
        "I started out as a paralegal before going back to law school.",
        "I worked in restaurant management for ten years before switching to tech.",
        "I founded my own consulting firm back in 2019.",
        "I spent eight years as a journalist at the Toronto Star before transitioning into communications, and now I run PR for a nonprofit.",
    ],
    "professional.expertise": [
        "I specialize in immigration law, specifically asylum cases.",
        "I'm certified as a project manager through PMI.",
        "I've been doing data analysis with Python for about eight years.",
    ],
    "professional.financial": [
        "I'm trying to max out my 401k contributions this year.",
        "I'm about halfway through paying off my student loans.",
        "I keep a pretty detailed monthly budget in a spreadsheet.",
    ],
    "education.formal": [
        "I got my bachelor's in biology from UC Davis back in 2015.",
        "I'm currently working on my MBA part-time at night.",
        "I have a master's in social work from Columbia.",
        "I did my undergrad in computer science at IIT Bombay, then came to the US for my PhD at MIT, which I finished in 2020.",
    ],
    "education.informal": [
        "I taught myself guitar using YouTube videos during quarantine.",
        "I just finished a data science bootcamp through Coursera.",
        "I take pottery classes at the community center on Saturday mornings.",
        "I learned Korean through a combination of Duolingo, K-dramas, and a tutor I found online who I've been meeting with weekly for two years.",
    ],
    "living.residence": [
        "I rent a two-bedroom apartment in the Mission District.",
        "I bought a small house in Decatur about three years ago.",
        "I live with two roommates in a converted warehouse in Brooklyn.",
        "I own a condo in downtown Seattle that I bought in 2019, it's a one-bedroom on the 12th floor with a view of the Space Needle.",
    ],
    "living.history": [
        "I grew up in a small town outside of Portland, Oregon.",
        "I moved to Chicago from Seoul when I was fifteen.",
        "I've lived in five different cities in the past decade.",
    ],
    "living.environment": [
        "My commute is about forty minutes by train each way.",
        "I love my neighborhood because everything is walking distance.",
        "I prefer living somewhere quiet, even if it means a longer commute.",
    ],
    "activities.hobbies": [
        "I've been really into birdwatching lately, especially on weekend mornings.",
        "I collect vintage vinyl records, mostly jazz from the sixties.",
        "I spend most of my free time working on my vegetable garden.",
    ],
    "activities.fitness": [
        "I run about twenty miles a week, usually before work.",
        "I play pickup basketball at the Y every Thursday night.",
        "I've been doing CrossFit for about two years at a box near my office.",
    ],
    "activities.creative": [
        "I paint watercolors, mostly landscapes from places I've visited.",
        "I've been playing piano since I was seven years old.",
        "I write short fiction in my spare time, nothing published yet though.",
    ],
    "activities.entertainment": [
        "I'm currently rewatching The Wire for probably the fourth time.",
        "I mostly read science fiction, especially anything by Ursula Le Guin.",
        "I listen to a lot of true crime podcasts during my commute.",
    ],
    "travel.history": [
        "I spent three weeks backpacking through Vietnam last summer.",
        "I've been to Japan twice, once to Tokyo and once to Kyoto.",
        "The best trip I ever took was two weeks in Patagonia.",
        "Last year we did a big Europe trip, spent a week in Italy visiting Rome and Florence, then took the train to Switzerland for five days in the Alps.",
    ],
    "travel.aspirations": [
        "I really want to visit Iceland and see the northern lights someday.",
        "We're planning a family trip to Costa Rica for next winter.",
        "Portugal has been on my bucket list for years now.",
    ],
    "possessions.vehicles": [
        "I drive a 2019 Honda CR-V that I bought used last year.",
        "I bike to work most days on my Specialized hybrid.",
        "I don't own a car, I just use public transit and Lyft.",
    ],
    "possessions.pets": [
        "I have two rescue cats named Mochi and Dumpling.",
        "My dog Bruno is a six-year-old golden retriever mix.",
        "I keep a small aquarium with about a dozen tropical fish.",
        "We have three pets: a labrador named Cooper who's eight, a cat named Whiskers who's about five, and a rabbit called Biscuit that my daughter got for her birthday.",
    ],
    "possessions.property": [
        "I own a small cabin up in Tahoe that I rent out sometimes.",
        "I inherited my grandmother's antique jewelry collection.",
        "I have a storage unit full of my late father's woodworking tools.",
    ],
    "worldview.beliefs": [
        "I was raised Catholic but don't really practice anymore.",
        "I'm Buddhist and try to meditate every morning.",
        "I'm pretty spiritual but not religious in any traditional sense.",
    ],
    "worldview.values": [
        "I believe family should always come first, no matter what.",
        "Honesty is really important to me, even when it's uncomfortable.",
        "I try to live simply and not accumulate too much stuff.",
    ],
    "worldview.political": [
        "I lean progressive on most issues, especially environmental policy.",
        "I volunteer with a local voter registration organization.",
        "I try to stay informed but honestly avoid political arguments.",
    ],
    "social.community": [
        "I volunteer at the food bank every other Saturday morning.",
        "I'm on the board of my neighborhood association.",
        "I'm part of a book club that meets once a month at the library.",
    ],
    "social.digital": [
        "I'm pretty active on Instagram, mostly posting travel photos.",
        "I deleted Facebook years ago and don't miss it at all.",
        "I use LinkedIn for work stuff but that's about it for social media.",
    ],
    "social.communication": [
        "I'm definitely more of a texter than a phone call person.",
        "I prefer face-to-face conversations over video calls when possible.",
        "I tend to be pretty direct in how I communicate, maybe too direct sometimes.",
    ],
}

NEGATIVE_EXAMPLES = [
    {
        "bad": "I like things.",
        "reason": "Too vague, no extractable facts",
    },
    {
        "bad": "The person has a dog named Max.",
        "reason": "Third-person, should be first-person",
    },
    {
        "bad": "Do you want to know about my hobbies?",
        "reason": "Question instead of statement",
    },
    {
        "bad": "I am an individual who currently maintains employment in the technology sector.",
        "reason": "Overly formal, unnatural language",
    },
    {
        "bad": "I have some pets.",
        "reason": "No specific details to extract",
    },
    {
        "bad": "My name is [NAME] and I live in [CITY].",
        "reason": "Placeholder text instead of realistic details",
    },
    {
        "bad": "I enjoy various recreational activities in my leisure time.",
        "reason": "Generic, no concrete facts",
    },
]

DOMAIN_WEIGHTS = {
    "identity.core": 0.04,
    "identity.cultural": 0.03,
    "identity.legal": 0.02,
    "psychology.personality": 0.03,
    "psychology.cognition": 0.02,
    "psychology.emotional": 0.02,
    "physical.appearance": 0.02,
    "physical.health": 0.04,
    "physical.wellness": 0.03,
    "physical.accessibility": 0.01,
    "relationships.family": 0.06,
    "relationships.romantic": 0.04,
    "relationships.social": 0.04,
    "professional.employment": 0.06,
    "professional.career": 0.04,
    "professional.expertise": 0.03,
    "professional.financial": 0.03,
    "education.formal": 0.04,
    "education.informal": 0.02,
    "living.residence": 0.03,
    "living.history": 0.02,
    "living.environment": 0.02,
    "activities.hobbies": 0.04,
    "activities.fitness": 0.03,
    "activities.creative": 0.02,
    "activities.entertainment": 0.02,
    "travel.history": 0.02,
    "travel.aspirations": 0.01,
    "possessions.vehicles": 0.02,
    "possessions.pets": 0.02,
    "possessions.property": 0.01,
    "worldview.beliefs": 0.02,
    "worldview.values": 0.02,
    "worldview.political": 0.02,
    "social.community": 0.02,
    "social.digital": 0.02,
    "social.communication": 0.02,
}

TEMPORAL_WEIGHTS = {
    "current": 0.50,
    "historical": 0.30,
    "recurring": 0.15,
    "future": 0.05,
}


class TemporalType(str, Enum):
    CURRENT = "current"
    HISTORICAL = "historical"
    RECURRING = "recurring"
    FUTURE = "future"


@dataclass
class Persona:
    age_range: str
    occupation: str
    life_stage: str
    communication_style: str
    background: str

    def to_prompt_context(self) -> str:
        return (
            f"a {self.age_range} {self.occupation} who is {self.life_stage}, "
            f"communicates in a {self.communication_style} manner, "
            f"and has a {self.background} background"
        )


@dataclass
class TrainingExample:
    """A training example pairing input fragment with expected fact extraction output.

    This is the core unit for supervised training of the fact extraction model.
    """

    fragment: ConversationFragment
    expected_output: RawFactSet

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "input": {
                "fragment_id": self.fragment.fragment_id,
                "text": self.fragment.text,
                "speaker_id": self.fragment.speaker_id,
                "context": self.fragment.context,
            },
            "expected_output": self.expected_output.model_dump(),
        }


PERSONA_COMPONENTS = {
    "age_ranges": [
        "18-25 year old",
        "26-35 year old",
        "36-45 year old",
        "46-55 year old",
        "56-65 year old",
        "66+ year old",
    ],
    "occupations": [
        "software engineer",
        "nurse",
        "teacher",
        "small business owner",
        "artist",
        "lawyer",
        "construction worker",
        "stay-at-home parent",
        "retired professional",
        "graduate student",
        "chef",
        "financial analyst",
        "social worker",
        "marketing manager",
        "freelance writer",
        "mechanic",
        "doctor",
        "sales representative",
        "nonprofit director",
        "warehouse worker",
    ],
    "life_stages": [
        "newly graduated and starting their career",
        "mid-career and established in their field",
        "transitioning between careers",
        "raising young children",
        "empty-nester whose children have moved out",
        "recently married",
        "going through a divorce",
        "caring for aging parents",
        "planning for retirement",
        "recently retired and adjusting",
        "single and dating",
        "in a long-term relationship",
        "recovering from a major life change",
        "pursuing a passion project",
        "dealing with a health challenge",
    ],
    "communication_styles": [
        "casual and conversational",
        "formal and precise",
        "enthusiastic and expressive",
        "reserved and thoughtful",
        "humorous and lighthearted",
        "direct and matter-of-fact",
        "warm and supportive",
        "analytical and detailed",
    ],
    "backgrounds": [
        "urban upbringing",
        "rural upbringing",
        "suburban middle-class",
        "working-class immigrant family",
        "multicultural household",
        "military family",
        "academic family",
        "entrepreneurial family",
        "single-parent household",
        "close-knit extended family",
    ],
}


def generate_random_persona() -> Persona:
    return Persona(
        age_range=random.choice(PERSONA_COMPONENTS["age_ranges"]),
        occupation=random.choice(PERSONA_COMPONENTS["occupations"]),
        life_stage=random.choice(PERSONA_COMPONENTS["life_stages"]),
        communication_style=random.choice(PERSONA_COMPONENTS["communication_styles"]),
        background=random.choice(PERSONA_COMPONENTS["backgrounds"]),
    )


def _format_negative_examples() -> str:
    """Format negative examples for the system prompt."""
    lines = []
    for ex in NEGATIVE_EXAMPLES:
        lines.append(f'  BAD: "{ex["bad"]}"')
        lines.append(f'  WHY: {ex["reason"]}')
        lines.append("")
    return "\n".join(lines)


def _format_few_shot_examples(domain: str) -> str:
    """Format few-shot examples for a specific domain."""
    examples = FEW_SHOT_EXAMPLES.get(domain, [])
    if not examples:
        return ""

    formatted = "\n".join(f'  - "{ex}"' for ex in examples)
    return f"""
EXAMPLES OF GOOD STATEMENTS FOR THIS DOMAIN:
{formatted}

Your generated statements should be similar in style and specificity, but with DIFFERENT content."""


TRAINING_DATA_SYSTEM_PROMPT = """You are a synthetic training data generator for a fact extraction system. Your task is to generate realistic first-person conversational statements AND the corresponding structured facts that should be extracted from each statement.

You will generate training examples where each example contains:
1. A natural first-person statement (what the user says)
2. The entities mentioned in the statement
3. The facts that should be extracted from the statement

CRITICAL REQUIREMENTS FOR STATEMENTS:
- FIRST-PERSON ONLY: Every statement MUST use "I", "my", "me", "we", "our"
- NATURAL SPEECH: Write as people actually speak in casual conversation
- EXTRACTABLE FACTS: Include clear personal information that can be extracted
- REALISTIC DETAILS: Include specific but plausible details (names, places, numbers)
- CULTURALLY DIVERSE: Represent diverse backgrounds globally

CRITICAL REQUIREMENTS FOR FACT EXTRACTION:
- Extract ALL facts present in the statement
- Each fact should have a clear relation type and surface form
- Identify ALL referenced entities (people, places, organizations, pets, etc.)
- Assign appropriate entity types (Person/Name, Place/City, Pet/Dog, etc.)
- Use the domain taxonomy for categorizing facts

RELATION TYPES TO USE:
- Identity: has_name, has_nickname, has_age, has_pronouns, has_heritage, has_citizenship
- Physical: has_height, has_appearance, has_allergy, has_condition, takes_medication
- Relationships: has_spouse, has_child, has_parent, has_sibling, has_friend, relationship_status
- Professional: has_occupation, works_at, has_role, has_skill, has_certification
- Education: has_degree, attended_school, studied_subject, graduated_year
- Living: lives_in, lived_in, residence_type, neighborhood
- Activities: has_hobby, plays_sport, practices_activity, enjoys_entertainment
- Travel: visited_place, wants_to_visit, favorite_destination
- Possessions: owns_pet, owns_vehicle, owns_property
- Worldview: has_belief, has_value, political_view
- Social: member_of, volunteers_at, uses_platform

TEMPORAL MARKERS:
- current: Facts that are currently true
- historical: Facts about the past
- recurring: Habitual or regular occurrences
- future: Plans or aspirations

OUTPUT FORMAT:
Return a JSON object with an "examples" array. Each example should have:
{
  "examples": [
    {
      "statement": "The natural first-person statement",
      "entities": [
        {"id": "e1", "mention": "exact text from statement", "type": "Entity/Type"}
      ],
      "facts": [
        {
          "domain": "domain.subdomain",
          "relation": "relation_type",
          "surface": "Natural language description of the fact",
          "entities": ["e1"],
          "temporal": "current|historical|recurring|future",
          "confidence": 0.95
        }
      ]
    }
  ]
}

EXAMPLE OUTPUT:
{
  "examples": [
    {
      "statement": "My wife Sofia and I moved to Portland three years ago after I got the job at Intel.",
      "entities": [
        {"id": "e1", "mention": "Sofia", "type": "Person/Spouse"},
        {"id": "e2", "mention": "Portland", "type": "Place/City"},
        {"id": "e3", "mention": "Intel", "type": "Organization/Company"}
      ],
      "facts": [
        {"domain": "relationships.romantic", "relation": "has_spouse", "surface": "Speaker is married to Sofia", "entities": ["e1"], "temporal": "current", "confidence": 0.98},
        {"domain": "living.residence", "relation": "lives_in", "surface": "Speaker lives in Portland", "entities": ["e2"], "temporal": "current", "confidence": 0.95},
        {"domain": "living.history", "relation": "moved_to", "surface": "Speaker moved to Portland three years ago", "entities": ["e2"], "temporal": "historical", "confidence": 0.95},
        {"domain": "professional.employment", "relation": "works_at", "surface": "Speaker works at Intel", "entities": ["e3"], "temporal": "current", "confidence": 0.90}
      ]
    }
  ]
}"""


def build_training_data_prompt(
    domain: str,
    count: int,
    persona: Persona,
    temporal_type: TemporalType | None = None,
) -> str:
    """Build prompt for generating training data with statements and expected facts."""
    domain_desc = DOMAIN_DESCRIPTIONS.get(domain, domain)
    few_shot_section = _format_few_shot_examples(domain)

    temporal_guidance = ""
    if temporal_type:
        temporal_map = {
            TemporalType.CURRENT: "present tense, about current state",
            TemporalType.HISTORICAL: "past tense, about past experiences or history",
            TemporalType.RECURRING: "habitual actions or regular occurrences",
            TemporalType.FUTURE: "future plans, goals, or aspirations",
        }
        temporal_guidance = (
            f"\nTEMPORAL FOCUS: Generate statements that are {temporal_map[temporal_type]}."
        )

    return f"""Generate {count} training examples for the domain: {domain} ({domain_desc}).

PERSONA CONTEXT: Write as if you are {persona.to_prompt_context()}. The statements should feel authentic to this persona.
{temporal_guidance}
PRIMARY DOMAIN: {domain}
{few_shot_section}
REQUIREMENTS:
- Each statement should be 10-50 words
- Include specific, extractable details (names, places, numbers, relationships)
- Mix single-fact statements with richer multi-fact statements
- For each statement, extract ALL facts present (may include facts from related domains)
- Identify ALL entities mentioned and assign appropriate types
- Use diverse names from various cultures (not just Western names)
- Include a mix of locations globally

Generate exactly {count} complete training examples now, each with statement, entities, and facts:"""


def _parse_training_examples_from_response(
    content: str,
    domain: str,
    speaker_id: str = "synthetic_llm",
) -> list[TrainingExample]:
    """Parse training examples from LLM response with statements and facts."""
    if not content:
        return []

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return []

    examples_data = []
    if isinstance(parsed, dict) and "examples" in parsed:
        examples_data = parsed["examples"]
    elif isinstance(parsed, list):
        examples_data = parsed
    else:
        return []

    training_examples = []
    for ex in examples_data:
        if not isinstance(ex, dict):
            continue

        statement = ex.get("statement", "")
        if not statement or not isinstance(statement, str):
            continue

        # Create the ConversationFragment (input)
        fragment = ConversationFragment(
            text=statement.strip(),
            speaker_id=speaker_id,
            context=f"domain:{domain}",
        )

        # Parse entities
        entities_data = ex.get("entities", [])
        referenced_entities: list[ReferencedEntity] = []
        for ent in entities_data:
            if isinstance(ent, dict):
                try:
                    referenced_entities.append(
                        ReferencedEntity(
                            entity_id=ent.get("id", f"e{len(referenced_entities)+1}"),
                            mention=ent.get("mention", ""),
                            inferred_type=ent.get("type", "Unknown"),
                            confidence=ent.get("confidence", 0.9),
                        )
                    )
                except (KeyError, TypeError, ValueError) as e:
                    # Skip malformed entities from LLM output
                    logger.debug(f"Skipping malformed entity: {e}")
                    continue

        # Parse facts
        facts_data = ex.get("facts", [])
        facts = []
        for i, fact_data in enumerate(facts_data):
            if isinstance(fact_data, dict):
                try:
                    # Parse temporal marker if present
                    temporal_marker = None
                    temporal_type = fact_data.get("temporal")
                    if temporal_type:
                        temporal_marker = TemporalMarker(
                            type=temporal_type,
                            reference=None,
                        )

                    facts.append(
                        Fact(
                            fact_id=f"f{i+1}",
                            fact_domain=fact_data.get("domain", domain),
                            surface_form=fact_data.get("surface", ""),
                            subject="speaker",
                            relation_type=fact_data.get("relation", "unknown"),
                            object_entities=fact_data.get("entities", []),
                            confidence=fact_data.get("confidence", 0.9),
                            temporal_marker=temporal_marker,
                        )
                    )
                except (KeyError, TypeError, ValueError) as e:
                    # Skip malformed facts from LLM output
                    logger.debug(f"Skipping malformed fact: {e}")
                    continue

        # Create the RawFactSet (expected output)
        expected_output = RawFactSet(
            fragment_id=fragment.fragment_id,
            speaker_id=speaker_id,
            referenced_entities=referenced_entities,
            facts=facts,
        )

        training_examples.append(
            TrainingExample(
                fragment=fragment,
                expected_output=expected_output,
            )
        )

    return training_examples


class GenerationConfig:
    """Configuration for fragment generation."""

    def __init__(
        self,
        count_per_request: int = 10,
        temperature: float = 0.9,
        max_tokens: int = 2000,
        validate_output: bool = True,
    ):
        self.count_per_request = count_per_request
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.validate_output = validate_output


class LLMFragmentGenerator:
    """Generator for synthetic training data using OpenAI API.

    Generates training examples that pair input statements with expected
    fact extractions for supervised learning.

    Usage:
        generator = LLMFragmentGenerator()
        examples = generator.generate(domain="identity.core", count=10)
        examples = generator.generate_all_domains(count_per_domain=5)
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

    def _call_api(
        self,
        domain: str,
        count: int,
        persona: Persona,
        temporal_type: TemporalType | None = None,
    ) -> list[TrainingExample]:
        """Make API call and return parsed TrainingExamples."""
        prompt = build_training_data_prompt(domain, count, persona, temporal_type)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": TRAINING_DATA_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        content = response.choices[0].message.content
        if content is None:
            return []
        return _parse_training_examples_from_response(content, domain)

    def generate(
        self,
        domain: str,
        count: int = 5,
        persona: Persona | None = None,
        temporal_type: TemporalType | None = None,
    ) -> list[TrainingExample]:
        """Generate training examples with statements and expected fact extractions.

        Each training example contains:
        - fragment: The input ConversationFragment
        - expected_output: The RawFactSet with entities and facts

        Args:
            domain: The domain to generate for (e.g., "identity.core")
            count: Number of training examples to generate
            persona: Optional persona context; random if not provided
            temporal_type: Optional temporal focus

        Returns:
            List of TrainingExample objects
        """
        if persona is None:
            persona = generate_random_persona()

        examples = self._call_api(domain, count, persona, temporal_type)

        if self.config.validate_output:
            examples = [
                ex
                for ex in examples
                if validate_fragment(ex.fragment) and len(ex.expected_output.facts) > 0
            ]

        return examples

    def generate_multi(
        self,
        domains: list[str],
        count_per_domain: int = 5,
        show_progress: bool = True,
    ) -> list[TrainingExample]:
        """Generate training examples for multiple domains.

        Args:
            domains: List of domains to generate for
            count_per_domain: Number of examples per domain
            show_progress: Whether to print progress

        Returns:
            List of TrainingExample objects from all domains
        """
        all_examples = []

        for i, domain in enumerate(domains):
            if show_progress:
                logger.info(f"Generating training data for {domain} ({i+1}/{len(domains)})...")

            persona = generate_random_persona()
            temporal_type = select_temporal_type()
            examples = self.generate(
                domain=domain,
                count=count_per_domain,
                persona=persona,
                temporal_type=temporal_type,
            )
            all_examples.extend(examples)

        return all_examples

    def generate_all_domains(
        self,
        count_per_domain: int = 5,
        show_progress: bool = True,
    ) -> list[TrainingExample]:
        """Generate training examples for all 37 domains.

        Args:
            count_per_domain: Number of examples per domain
            show_progress: Whether to print progress

        Returns:
            List of TrainingExample objects from all domains
        """
        return self.generate_multi(
            domains=HIERARCHICAL_DOMAINS,
            count_per_domain=count_per_domain,
            show_progress=show_progress,
        )


def validate_fragment(fragment: ConversationFragment) -> bool:
    text = fragment.text.lower()
    first_person_markers = ["i ", "i'", "my ", "mine", "we ", "we'", "our ", "us ", " me ", " me."]
    has_first_person = any(marker in text for marker in first_person_markers)
    is_reasonable_length = 10 <= len(fragment.text) <= 500
    not_question = "?" not in fragment.text
    return has_first_person and is_reasonable_length and not_question


def select_domain() -> str:
    """Select a random domain based on weights."""
    domains = list(DOMAIN_WEIGHTS.keys())
    weights = list(DOMAIN_WEIGHTS.values())
    return random.choices(domains, weights=weights)[0]


def select_temporal_type() -> TemporalType:
    """Select a temporal type based on distribution."""
    types = list(TemporalType)
    weights = [TEMPORAL_WEIGHTS[t.value] for t in types]
    return random.choices(types, weights=weights)[0]


def get_top_level_domain(domain: str) -> str:
    """Extract the top-level domain from a hierarchical domain."""
    return domain.split(".")[0] if "." in domain else domain


def contains_first_person(text: str) -> bool:
    """Check if text contains first-person pronouns."""
    first_person = [
        "i ",
        "i'",
        "i,",
        "my ",
        "mine",
        "we ",
        "we'",
        "our ",
        "us ",
        " me ",
        " me.",
        " me,",
        " me!",
        "to me",
        "for me",
        "myself",
    ]
    text_lower = text.lower()
    return any(pronoun in text_lower for pronoun in first_person)
