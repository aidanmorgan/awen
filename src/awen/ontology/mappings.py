"""Domain-to-ontology mappings for fact normalization.

This module defines how different fact domains map to ontology properties across
35 comprehensive person-centric domains.
"""

from .vocabularies import CUSTOM_NS, FOAF_NS, SCHEMA_NS

DOMAIN_TO_NAMESPACE = {
    "identity": "schema",  # Schema.org Person identity properties
    "languages": "schema",  # knowsLanguage
    "personality": "custom",  # personality traits, thinking styles
    "physical_characteristics": "custom",  # hair color, handedness, etc.
    "health": "schema",  # hasHealthCondition + custom extensions
    "nutrition": "custom",  # dietary restrictions, supplements
    "cognition": "custom",  # learning styles, decision-making
    "family_immediate": "schema",  # spouse, children, parent, sibling
    "family_extended": "custom",  # grandparent, aunt, cousin, etc.
    "romantic": "custom",  # partner, dating, relationship status
    "friendships": "schema",  # knows, colleague
    "employment_current": "schema",  # jobTitle, worksFor
    "career_history": "custom",  # previous employers, career trajectory
    "entrepreneurship": "custom",  # founded, coFounder, boardMember
    "financial": "schema",  # owns, netWorth + custom
    "education_formal": "schema",  # alumniOf, hasCredential
    "education_continuing": "custom",  # certifications, courses
    "skills": "schema",  # knowsAbout + custom extensions
    "expertise": "custom",  # thought leadership, publications
    "residence_current": "schema",  # homeLocation, address
    "residence_history": "custom",  # previousResidence, hometown
    "geographic": "custom",  # timeZone, frequented locations
    "hobbies": "foaf",  # interest, topic_interest
    "sports_fitness": "custom",  # playsSport, fitnessRoutine
    "creative_pursuits": "custom",  # artisticMedium, musicalGenre
    "media_consumption": "custom",  # favoriteBook, podcastListened
    "gaming": "custom",  # playsVideoGame, gamingPlatform
    "travel_history": "custom",  # visited, travelDate
    "travel_plans": "custom",  # bucketListDestination
    "vehicles": "custom",  # ownsCar, transportationMode
    "pets_animals": "custom",  # hasPet, petName, petSpecies
    "possessions": "schema",  # owns + custom collections
    "beliefs_religious": "custom",  # religion, denomination
    "beliefs_philosophical": "custom",  # philosophy, ethicalFramework
    "political": "custom",  # politicalAffiliation, ideology
    "community_memberships": "schema",  # memberOf, affiliation
    "volunteering": "custom",  # volunteersWith, volunteerRole
    "digital_identity": "custom",  # socialMediaProfile, username
    "technology_usage": "custom",  # operatingSystem, preferredSoftware
    "life_events": "custom",  # lifeEvent, milestone
    "food_preferences": "custom",  # favoriteFood, cuisinePreference
    "aesthetic_preferences": "custom",  # designStyle, fashionStyle
    "goals_aspirations": "custom",  # goal, aspiration, bucketListItem
    "communication": "custom",  # communicationPreference, style
    "habits_routines": "custom",  # habit, morningRoutine, sleepPattern
    "professional": "schema",  # alias for employment_current
    "education": "schema",  # alias for education_formal
    "family": "schema",  # alias for family_immediate
    "pets": "custom",  # alias for pets_animals
    "interests": "foaf",  # alias for hobbies
    "activities": "custom",  # general activities
    "travel": "custom",  # alias for travel_history
    "residence": "schema",  # alias for residence_current
    "preferences": "custom",  # general preferences
    "social": "schema",  # social relationships
}

RELATION_TO_PROPERTY = {
    "name": {"uri": f"{SCHEMA_NS}name", "label": "name"},
    "given_name": {"uri": f"{SCHEMA_NS}givenName", "label": "givenName"},
    "family_name": {"uri": f"{SCHEMA_NS}familyName", "label": "familyName"},
    "preferred_name": {"uri": f"{CUSTOM_NS}preferredName", "label": "preferredName"},
    "pronouns": {"uri": f"{CUSTOM_NS}pronouns", "label": "pronouns"},
    "gender_identity": {"uri": f"{CUSTOM_NS}genderIdentity", "label": "genderIdentity"},
    "birth_date": {"uri": f"{SCHEMA_NS}birthDate", "label": "birthDate"},
    "birth_place": {"uri": f"{SCHEMA_NS}birthPlace", "label": "birthPlace"},
    "gender": {"uri": f"{SCHEMA_NS}gender", "label": "gender"},
    "nationality": {"uri": f"{SCHEMA_NS}nationality", "label": "nationality"},
    "cultural_identity": {"uri": f"{CUSTOM_NS}culturalIdentity", "label": "culturalIdentity"},
    "heritage": {"uri": f"{CUSTOM_NS}heritage", "label": "heritage"},
    "neurodivergence": {"uri": f"{CUSTOM_NS}neurodivergence", "label": "neurodivergence"},
    "knows_language": {"uri": f"{SCHEMA_NS}knowsLanguage", "label": "knowsLanguage"},
    "native_language": {"uri": f"{CUSTOM_NS}nativeLanguage", "label": "nativeLanguage"},
    "language_proficiency": {
        "uri": f"{CUSTOM_NS}languageProficiency",
        "label": "languageProficiency",
    },
    "learning_language": {"uri": f"{CUSTOM_NS}learningLanguage", "label": "learningLanguage"},
    "personality_trait": {"uri": f"{CUSTOM_NS}personalityTrait", "label": "personalityTrait"},
    "learning_style": {"uri": f"{CUSTOM_NS}learningStyle", "label": "learningStyle"},
    "thinking_style": {"uri": f"{CUSTOM_NS}thinkingStyle", "label": "thinkingStyle"},
    "decision_making_style": {
        "uri": f"{CUSTOM_NS}decisionMakingStyle",
        "label": "decisionMakingStyle",
    },
    "has_condition": {"uri": f"{SCHEMA_NS}hasHealthCondition", "label": "hasHealthCondition"},
    "chronic_condition": {"uri": f"{CUSTOM_NS}chronicCondition", "label": "chronicCondition"},
    "mental_health_condition": {
        "uri": f"{CUSTOM_NS}mentalHealthCondition",
        "label": "mentalHealthCondition",
    },
    "disability": {"uri": f"{CUSTOM_NS}disability", "label": "disability"},
    "allergy": {"uri": f"{CUSTOM_NS}allergyTo", "label": "allergyTo"},
    "food_allergy": {"uri": f"{CUSTOM_NS}foodAllergy", "label": "foodAllergy"},
    "medication": {"uri": f"{CUSTOM_NS}medication", "label": "medication"},
    "uses_glasses": {"uri": f"{CUSTOM_NS}usesGlasses", "label": "usesGlasses"},
    "uses_hearing_aid": {"uri": f"{CUSTOM_NS}usesHearingAid", "label": "usesHearingAid"},
    "accessibility_need": {"uri": f"{CUSTOM_NS}accessibilityNeed", "label": "accessibilityNeed"},
    "dietary_restriction": {"uri": f"{CUSTOM_NS}dietaryRestriction", "label": "dietaryRestriction"},
    "food_intolerance": {"uri": f"{CUSTOM_NS}foodIntolerance", "label": "foodIntolerance"},
    "nutritional_supplement": {
        "uri": f"{CUSTOM_NS}nutritionalSupplement",
        "label": "nutritionalSupplement",
    },
    "job_title": {"uri": f"{SCHEMA_NS}jobTitle", "label": "jobTitle"},
    "works_for": {"uri": f"{SCHEMA_NS}worksFor", "label": "worksFor"},
    "has_occupation": {"uri": f"{SCHEMA_NS}hasOccupation", "label": "hasOccupation"},
    "professional_role": {"uri": f"{SCHEMA_NS}jobTitle", "label": "jobTitle"},
    "employment_type": {"uri": f"{CUSTOM_NS}employmentType", "label": "employmentType"},
    "reports_to": {"uri": f"{CUSTOM_NS}reportsTo", "label": "reportsTo"},
    "manages": {"uri": f"{CUSTOM_NS}manages", "label": "manages"},
    "previous_employer": {"uri": f"{CUSTOM_NS}previousEmployer", "label": "previousEmployer"},
    "career_field": {"uri": f"{CUSTOM_NS}careerField", "label": "careerField"},
    "founded": {"uri": f"{CUSTOM_NS}founded", "label": "founded"},
    "co_founder": {"uri": f"{CUSTOM_NS}coFounder", "label": "coFounder"},
    "board_member": {"uri": f"{CUSTOM_NS}boardMember", "label": "boardMember"},
    "advisor": {"uri": f"{CUSTOM_NS}advisor", "label": "advisor"},
    "investor": {"uri": f"{CUSTOM_NS}investor", "label": "investor"},
    "alumni_of": {"uri": f"{SCHEMA_NS}alumniOf", "label": "alumniOf"},
    "has_credential": {"uri": f"{SCHEMA_NS}hasCredential", "label": "hasCredential"},
    "graduated_from": {"uri": f"{SCHEMA_NS}alumniOf", "label": "alumniOf"},
    "degree": {"uri": f"{CUSTOM_NS}degree", "label": "degree"},
    "major": {"uri": f"{CUSTOM_NS}major", "label": "major"},
    "certification": {"uri": f"{CUSTOM_NS}certification", "label": "certification"},
    "completed_course": {"uri": f"{CUSTOM_NS}completedCourse", "label": "completedCourse"},
    "knows_about": {"uri": f"{SCHEMA_NS}knowsAbout", "label": "knowsAbout"},
    "has_skill": {"uri": f"{SCHEMA_NS}knowsAbout", "label": "knowsAbout"},
    "technical_skill": {"uri": f"{CUSTOM_NS}technicalSkill", "label": "technicalSkill"},
    "programming_language": {
        "uri": f"{CUSTOM_NS}programmingLanguage",
        "label": "programmingLanguage",
    },
    "soft_skill": {"uri": f"{CUSTOM_NS}softSkill", "label": "softSkill"},
    "plays_instrument": {"uri": f"{CUSTOM_NS}playsInstrument", "label": "playsInstrument"},
    "spouse": {"uri": f"{SCHEMA_NS}spouse", "label": "spouse"},
    "married_to": {"uri": f"{SCHEMA_NS}spouse", "label": "spouse"},
    "children": {"uri": f"{SCHEMA_NS}children", "label": "children"},
    "parent": {"uri": f"{SCHEMA_NS}parent", "label": "parent"},
    "sibling": {"uri": f"{SCHEMA_NS}sibling", "label": "sibling"},
    "grandparent": {"uri": f"{CUSTOM_NS}grandparent", "label": "grandparent"},
    "grandchild": {"uri": f"{CUSTOM_NS}grandchild", "label": "grandchild"},
    "aunt": {"uri": f"{CUSTOM_NS}aunt", "label": "aunt"},
    "uncle": {"uri": f"{CUSTOM_NS}uncle", "label": "uncle"},
    "cousin": {"uri": f"{CUSTOM_NS}cousin", "label": "cousin"},
    "step_parent": {"uri": f"{CUSTOM_NS}stepParent", "label": "stepParent"},
    "adopted_child": {"uri": f"{CUSTOM_NS}adoptedChild", "label": "adoptedChild"},
    "partner": {"uri": f"{CUSTOM_NS}partner", "label": "partner"},
    "relationship_status": {"uri": f"{CUSTOM_NS}relationshipStatus", "label": "relationshipStatus"},
    "dating": {"uri": f"{CUSTOM_NS}dating", "label": "dating"},
    "knows": {"uri": f"{SCHEMA_NS}knows", "label": "knows"},
    "close_friend": {"uri": f"{CUSTOM_NS}closeFriend", "label": "closeFriend"},
    "colleague": {"uri": f"{SCHEMA_NS}colleague", "label": "colleague"},
    "home_location": {"uri": f"{SCHEMA_NS}homeLocation", "label": "homeLocation"},
    "work_location": {"uri": f"{SCHEMA_NS}workLocation", "label": "workLocation"},
    "lives_in": {"uri": f"{SCHEMA_NS}homeLocation", "label": "homeLocation"},
    "current_residence": {"uri": f"{CUSTOM_NS}currentResidence", "label": "currentResidence"},
    "previous_residence": {"uri": f"{CUSTOM_NS}previousResidence", "label": "previousResidence"},
    "hometown": {"uri": f"{CUSTOM_NS}hometown", "label": "hometown"},
    "housing_type": {"uri": f"{CUSTOM_NS}housingType", "label": "housingType"},
    "interest": {"uri": f"{FOAF_NS}interest", "label": "interest"},
    "hobby": {"uri": f"{CUSTOM_NS}hobby", "label": "hobby"},
    "activity/hobby": {"uri": f"{FOAF_NS}interest", "label": "interest"},
    "topic_interest": {"uri": f"{FOAF_NS}topic_interest", "label": "topic_interest"},
    "collection": {"uri": f"{CUSTOM_NS}collection", "label": "collection"},
    "plays_sport": {"uri": f"{CUSTOM_NS}playsSport", "label": "playsSport"},
    "fitness_routine": {"uri": f"{CUSTOM_NS}fitnessRoutine", "label": "fitnessRoutine"},
    "exercise": {"uri": f"{CUSTOM_NS}fitnessRoutine", "label": "fitnessRoutine"},
    "yoga_practice": {"uri": f"{CUSTOM_NS}yogaPractice", "label": "yogaPractice"},
    "artistic_medium": {"uri": f"{CUSTOM_NS}artisticMedium", "label": "artisticMedium"},
    "musical_genre": {"uri": f"{CUSTOM_NS}musicalGenre", "label": "musicalGenre"},
    "writing_genre": {"uri": f"{CUSTOM_NS}writingGenre", "label": "writingGenre"},
    "creative_project": {"uri": f"{CUSTOM_NS}creativeProject", "label": "creativeProject"},
    "favorite_book": {"uri": f"{CUSTOM_NS}favoriteBook", "label": "favoriteBook"},
    "favorite_movie": {"uri": f"{CUSTOM_NS}favoriteMovie", "label": "favoriteMovie"},
    "podcast_listened": {"uri": f"{CUSTOM_NS}podcastListened", "label": "podcastListened"},
    "music_preference": {"uri": f"{CUSTOM_NS}musicPreference", "label": "musicPreference"},
    "plays_video_game": {"uri": f"{CUSTOM_NS}playsVideoGame", "label": "playsVideoGame"},
    "gaming_platform": {"uri": f"{CUSTOM_NS}gamingPlatform", "label": "gamingPlatform"},
    "visited": {"uri": f"{CUSTOM_NS}visited", "label": "visited"},
    "bucket_list_destination": {
        "uri": f"{CUSTOM_NS}bucketListDestination",
        "label": "bucketListDestination",
    },
    "travel_style": {"uri": f"{CUSTOM_NS}travelStyle", "label": "travelStyle"},
    "owns_car": {"uri": f"{CUSTOM_NS}ownsCar", "label": "ownsCar"},
    "transportation_mode": {"uri": f"{CUSTOM_NS}transportationMode", "label": "transportationMode"},
    "pet_ownership": {"uri": f"{CUSTOM_NS}hasPet", "label": "hasPet"},
    "has_pet": {"uri": f"{CUSTOM_NS}hasPet", "label": "hasPet"},
    "pet_attribute": {"uri": f"{CUSTOM_NS}hasPet", "label": "hasPet"},
    "pet_name": {"uri": f"{CUSTOM_NS}petName", "label": "petName"},
    "pet_species": {"uri": f"{CUSTOM_NS}petSpecies", "label": "petSpecies"},
    "owns": {"uri": f"{SCHEMA_NS}owns", "label": "owns"},
    "possession": {"uri": f"{SCHEMA_NS}owns", "label": "owns"},
    "owns_device": {"uri": f"{CUSTOM_NS}ownsDevice", "label": "ownsDevice"},
    "religion": {"uri": f"{CUSTOM_NS}religion", "label": "religion"},
    "spiritual_practice": {"uri": f"{CUSTOM_NS}spiritualPractice", "label": "spiritualPractice"},
    "philosophy": {"uri": f"{CUSTOM_NS}philosophy", "label": "philosophy"},
    "political_affiliation": {
        "uri": f"{CUSTOM_NS}politicalAffiliation",
        "label": "politicalAffiliation",
    },
    "political_ideology": {"uri": f"{CUSTOM_NS}politicalIdeology", "label": "politicalIdeology"},
    "member_of": {"uri": f"{SCHEMA_NS}memberOf", "label": "memberOf"},
    "volunteers_with": {"uri": f"{CUSTOM_NS}volunteersWith", "label": "volunteersWith"},
    "mentors": {"uri": f"{CUSTOM_NS}mentors", "label": "mentors"},
    "social_media_profile": {
        "uri": f"{CUSTOM_NS}socialMediaProfile",
        "label": "socialMediaProfile",
    },
    "username": {"uri": f"{CUSTOM_NS}username", "label": "username"},
    "github_profile": {"uri": f"{CUSTOM_NS}githubProfile", "label": "githubProfile"},
    "operating_system": {"uri": f"{CUSTOM_NS}operatingSystem", "label": "operatingSystem"},
    "preferred_software": {"uri": f"{CUSTOM_NS}preferredSoftware", "label": "preferredSoftware"},
    "life_event": {"uri": f"{CUSTOM_NS}lifeEvent", "label": "lifeEvent"},
    "milestone": {"uri": f"{CUSTOM_NS}milestone", "label": "milestone"},
    "marriage_date": {"uri": f"{CUSTOM_NS}marriageDate", "label": "marriageDate"},
    "preference": {"uri": f"{CUSTOM_NS}prefers", "label": "prefers"},
    "prefers": {"uri": f"{CUSTOM_NS}prefers", "label": "prefers"},
    "dislikes": {"uri": f"{CUSTOM_NS}dislikes", "label": "dislikes"},
    "favorite": {"uri": f"{CUSTOM_NS}prefers", "label": "prefers"},
    "favorite_food": {"uri": f"{CUSTOM_NS}favoriteFood", "label": "favoriteFood"},
    "cuisine_preference": {"uri": f"{CUSTOM_NS}cuisinePreference", "label": "cuisinePreference"},
    "design_style": {"uri": f"{CUSTOM_NS}designStyle", "label": "designStyle"},
    "fashion_style": {"uri": f"{CUSTOM_NS}fashionStyle", "label": "fashionStyle"},
    "goal": {"uri": f"{CUSTOM_NS}goal", "label": "goal"},
    "aspiration": {"uri": f"{CUSTOM_NS}aspiration", "label": "aspiration"},
    "career_goal": {"uri": f"{CUSTOM_NS}careerGoal", "label": "careerGoal"},
    "communication_preference": {
        "uri": f"{CUSTOM_NS}communicationPreference",
        "label": "communicationPreference",
    },
    "communication_style": {"uri": f"{CUSTOM_NS}communicationStyle", "label": "communicationStyle"},
    "habit": {"uri": f"{CUSTOM_NS}habit", "label": "habit"},
    "morning_routine": {"uri": f"{CUSTOM_NS}morningRoutine", "label": "morningRoutine"},
    "sleep_pattern": {"uri": f"{CUSTOM_NS}sleepPattern", "label": "sleepPattern"},
    "activity_location": {"uri": f"{CUSTOM_NS}frequentsLocation", "label": "frequentsLocation"},
    "activity_companion": {"uri": f"{SCHEMA_NS}knows", "label": "knows"},
    "practices": {"uri": f"{CUSTOM_NS}habit", "label": "habit"},
    "middle_name": {"uri": f"{SCHEMA_NS}additionalName", "label": "additionalName"},
    "additional_name": {"uri": f"{SCHEMA_NS}additionalName", "label": "additionalName"},
    "address": {"uri": f"{SCHEMA_NS}address", "label": "address"},
    "affiliated_with": {"uri": f"{SCHEMA_NS}affiliation", "label": "affiliation"},
    "affiliation": {"uri": f"{SCHEMA_NS}affiliation", "label": "affiliation"},
    "award": {"uri": f"{SCHEMA_NS}award", "label": "award"},
    "won_award": {"uri": f"{SCHEMA_NS}award", "label": "award"},
    "contact": {"uri": f"{SCHEMA_NS}contactPoint", "label": "contactPoint"},
    "contact_info": {"uri": f"{SCHEMA_NS}contactPoint", "label": "contactPoint"},
    "email_address": {"uri": f"{SCHEMA_NS}email", "label": "email"},
    "follows_person": {"uri": f"{SCHEMA_NS}follows", "label": "follows"},
    "follows_account": {"uri": f"{SCHEMA_NS}follows", "label": "follows"},
    "height": {"uri": f"{SCHEMA_NS}height", "label": "height"},
    "how_tall": {"uri": f"{SCHEMA_NS}height", "label": "height"},
    "title_prefix": {"uri": f"{SCHEMA_NS}honorificPrefix", "label": "honorificPrefix"},
    "honorific_prefix": {"uri": f"{SCHEMA_NS}honorificPrefix", "label": "honorificPrefix"},
    "title_suffix": {"uri": f"{SCHEMA_NS}honorificSuffix", "label": "honorificSuffix"},
    "honorific_suffix": {"uri": f"{SCHEMA_NS}honorificSuffix", "label": "honorificSuffix"},
    "net_worth": {"uri": f"{SCHEMA_NS}netWorth", "label": "netWorth"},
    "wealth": {"uri": f"{SCHEMA_NS}netWorth", "label": "netWorth"},
    "related_to": {"uri": f"{SCHEMA_NS}relatedTo", "label": "relatedTo"},
    "family_relation": {"uri": f"{SCHEMA_NS}relatedTo", "label": "relatedTo"},
    "phone": {"uri": f"{SCHEMA_NS}telephone", "label": "telephone"},
    "phone_number": {"uri": f"{SCHEMA_NS}telephone", "label": "telephone"},
    "weight": {"uri": f"{SCHEMA_NS}weight", "label": "weight"},
    "body_weight": {"uri": f"{SCHEMA_NS}weight", "label": "weight"},
    "account": {"uri": f"{FOAF_NS}account", "label": "account"},
    "online_account": {"uri": f"{FOAF_NS}account", "label": "account"},
    "current_project": {"uri": f"{FOAF_NS}currentProject", "label": "currentProject"},
    "working_on": {"uri": f"{FOAF_NS}currentProject", "label": "currentProject"},
    "past_project": {"uri": f"{FOAF_NS}pastProject", "label": "pastProject"},
    "worked_on": {"uri": f"{FOAF_NS}pastProject", "label": "pastProject"},
    "eye_color": {"uri": f"{CUSTOM_NS}eyeColor", "label": "eyeColor"},
    "hair_color": {"uri": f"{CUSTOM_NS}hairColor", "label": "hairColor"},
    "handedness": {"uri": f"{CUSTOM_NS}handedness", "label": "handedness"},
    "left_handed": {"uri": f"{CUSTOM_NS}handedness", "label": "handedness"},
    "right_handed": {"uri": f"{CUSTOM_NS}handedness", "label": "handedness"},
    "distinguishing_feature": {
        "uri": f"{CUSTOM_NS}distinguishingFeature",
        "label": "distinguishingFeature",
    },
    "blood_type": {"uri": f"{CUSTOM_NS}bloodType", "label": "bloodType"},
    "uses_mobility_aid": {"uri": f"{CUSTOM_NS}usesMobilityAid", "label": "usesMobilityAid"},
    "had_surgery": {"uri": f"{CUSTOM_NS}hadSurgery", "label": "hadSurgery"},
    "surgery": {"uri": f"{CUSTOM_NS}hadSurgery", "label": "hadSurgery"},
    "personality_type": {"uri": f"{CUSTOM_NS}personalityType", "label": "personalityType"},
    "mbti": {"uri": f"{CUSTOM_NS}personalityType", "label": "personalityType"},
    "enneagram": {"uri": f"{CUSTOM_NS}personalityType", "label": "personalityType"},
    "dialect": {"uri": f"{CUSTOM_NS}dialect", "label": "dialect"},
    "speaks_dialect": {"uri": f"{CUSTOM_NS}dialect", "label": "dialect"},
    "best_friend": {"uri": f"{CUSTOM_NS}bestFriend", "label": "bestFriend"},
    "friend_since": {"uri": f"{CUSTOM_NS}friendSince", "label": "friendSince"},
    "roommate": {"uri": f"{CUSTOM_NS}roommate", "label": "roommate"},
    "lives_with": {"uri": f"{CUSTOM_NS}roommate", "label": "roommate"},
    "in_law": {"uri": f"{CUSTOM_NS}inLaw", "label": "inLaw"},
    "step_child": {"uri": f"{CUSTOM_NS}stepChild", "label": "stepChild"},
    "chosen_family": {"uri": f"{CUSTOM_NS}chosenFamily", "label": "chosenFamily"},
    "engaged": {"uri": f"{CUSTOM_NS}engaged", "label": "engaged"},
    "engagement": {"uri": f"{CUSTOM_NS}engaged", "label": "engaged"},
    "anniversary": {"uri": f"{CUSTOM_NS}anniversaryDate", "label": "anniversaryDate"},
    "anniversary_date": {"uri": f"{CUSTOM_NS}anniversaryDate", "label": "anniversaryDate"},
    "divorce_date": {"uri": f"{CUSTOM_NS}divorceDate", "label": "divorceDate"},
    "divorced": {"uri": f"{CUSTOM_NS}divorceDate", "label": "divorceDate"},
    "employment_start": {"uri": f"{CUSTOM_NS}employmentStartDate", "label": "employmentStartDate"},
    "started_job": {"uri": f"{CUSTOM_NS}employmentStartDate", "label": "employmentStartDate"},
    "employment_end": {"uri": f"{CUSTOM_NS}employmentEndDate", "label": "employmentEndDate"},
    "left_job": {"uri": f"{CUSTOM_NS}employmentEndDate", "label": "employmentEndDate"},
    "income": {"uri": f"{CUSTOM_NS}incomeLevel", "label": "incomeLevel"},
    "income_level": {"uri": f"{CUSTOM_NS}incomeLevel", "label": "incomeLevel"},
    "salary_range": {"uri": f"{CUSTOM_NS}incomeLevel", "label": "incomeLevel"},
    "graduation_year": {"uri": f"{CUSTOM_NS}graduationYear", "label": "graduationYear"},
    "graduated": {"uri": f"{CUSTOM_NS}graduationYear", "label": "graduationYear"},
    "minor": {"uri": f"{CUSTOM_NS}minor", "label": "minor"},
    "minor_in": {"uri": f"{CUSTOM_NS}minor", "label": "minor"},
    "studied_abroad": {"uri": f"{CUSTOM_NS}studiedAbroad", "label": "studiedAbroad"},
    "study_abroad": {"uri": f"{CUSTOM_NS}studiedAbroad", "label": "studiedAbroad"},
    "bootcamp": {"uri": f"{CUSTOM_NS}bootcamp", "label": "bootcamp"},
    "attended_bootcamp": {"uri": f"{CUSTOM_NS}bootcamp", "label": "bootcamp"},
    "academic_honor": {"uri": f"{CUSTOM_NS}academicHonor", "label": "academicHonor"},
    "honors": {"uri": f"{CUSTOM_NS}academicHonor", "label": "academicHonor"},
    "skill_proficiency": {"uri": f"{CUSTOM_NS}skillProficiency", "label": "skillProficiency"},
    "proficiency_level": {"uri": f"{CUSTOM_NS}skillProficiency", "label": "skillProficiency"},
    "expertise_area": {"uri": f"{CUSTOM_NS}expertiseArea", "label": "expertiseArea"},
    "expert_in": {"uri": f"{CUSTOM_NS}expertiseArea", "label": "expertiseArea"},
    "framework": {"uri": f"{CUSTOM_NS}framework", "label": "framework"},
    "uses_framework": {"uri": f"{CUSTOM_NS}framework", "label": "framework"},
    "design_specialty": {"uri": f"{CUSTOM_NS}designSpecialty", "label": "designSpecialty"},
    "craft_skill": {"uri": f"{CUSTOM_NS}craftSkill", "label": "craftSkill"},
    "creative_skill": {"uri": f"{CUSTOM_NS}creativeSkill", "label": "creativeSkill"},
    "sports_skill": {"uri": f"{CUSTOM_NS}sportsSkill", "label": "sportsSkill"},
    "martial_art": {"uri": f"{CUSTOM_NS}martialArt", "label": "martialArt"},
    "practices_martial_art": {"uri": f"{CUSTOM_NS}martialArt", "label": "martialArt"},
    "published": {"uri": f"{CUSTOM_NS}published", "label": "published"},
    "published_work": {"uri": f"{CUSTOM_NS}published", "label": "published"},
    "speaking_engagement": {"uri": f"{CUSTOM_NS}speakingEngagement", "label": "speakingEngagement"},
    "gave_talk": {"uri": f"{CUSTOM_NS}speakingEngagement", "label": "speakingEngagement"},
    "thought_leadership": {"uri": f"{CUSTOM_NS}thoughtLeadership", "label": "thoughtLeadership"},
    "professional_development": {
        "uri": f"{CUSTOM_NS}professionalDevelopment",
        "label": "professionalDevelopment",
    },
    "mentor_for": {"uri": f"{CUSTOM_NS}mentorFor", "label": "mentorFor"},
    "neighborhood": {"uri": f"{CUSTOM_NS}neighborhood", "label": "neighborhood"},
    "lives_in_neighborhood": {"uri": f"{CUSTOM_NS}neighborhood", "label": "neighborhood"},
    "housing_ownership": {"uri": f"{CUSTOM_NS}housingOwnership", "label": "housingOwnership"},
    "owns_home": {"uri": f"{CUSTOM_NS}housingOwnership", "label": "housingOwnership"},
    "rents": {"uri": f"{CUSTOM_NS}housingOwnership", "label": "housingOwnership"},
    "regional_affiliation": {
        "uri": f"{CUSTOM_NS}regionalAffiliation",
        "label": "regionalAffiliation",
    },
    "from_region": {"uri": f"{CUSTOM_NS}regionalAffiliation", "label": "regionalAffiliation"},
    "time_zone": {"uri": f"{CUSTOM_NS}timeZone", "label": "timeZone"},
    "lives_in_timezone": {"uri": f"{CUSTOM_NS}timeZone", "label": "timeZone"},
    "indoor_activity": {"uri": f"{CUSTOM_NS}indoorActivity", "label": "indoorActivity"},
    "outdoor_activity": {"uri": f"{CUSTOM_NS}outdoorActivity", "label": "outdoorActivity"},
    "athletic_achievement": {
        "uri": f"{CUSTOM_NS}athleticAchievement",
        "label": "athleticAchievement",
    },
    "fitness_goal": {"uri": f"{CUSTOM_NS}fitnessGoal", "label": "fitnessGoal"},
    "performing_art": {"uri": f"{CUSTOM_NS}performingArt", "label": "performingArt"},
    "plays_board_game": {"uri": f"{CUSTOM_NS}playsBoardGame", "label": "playsBoardGame"},
    "board_game": {"uri": f"{CUSTOM_NS}playsBoardGame", "label": "playsBoardGame"},
    "tabletop_rpg": {"uri": f"{CUSTOM_NS}tabletopRPG", "label": "tabletopRPG"},
    "plays_rpg": {"uri": f"{CUSTOM_NS}tabletopRPG", "label": "tabletopRPG"},
    "game_genre": {"uri": f"{CUSTOM_NS}gameGenre", "label": "gameGenre"},
    "favorite_game_genre": {"uri": f"{CUSTOM_NS}gameGenre", "label": "gameGenre"},
    "favorite_tv_show": {"uri": f"{CUSTOM_NS}favoriteTVShow", "label": "favoriteTVShow"},
    "watches_show": {"uri": f"{CUSTOM_NS}favoriteTVShow", "label": "favoriteTVShow"},
    "streaming_service": {"uri": f"{CUSTOM_NS}streamingService", "label": "streamingService"},
    "uses_streaming": {"uri": f"{CUSTOM_NS}streamingService", "label": "streamingService"},
    "news_source": {"uri": f"{CUSTOM_NS}newsSource", "label": "newsSource"},
    "reads_news": {"uri": f"{CUSTOM_NS}newsSource", "label": "newsSource"},
    "travel_date": {"uri": f"{CUSTOM_NS}travelDate", "label": "travelDate"},
    "traveled_on": {"uri": f"{CUSTOM_NS}travelDate", "label": "travelDate"},
    "travel_companion": {"uri": f"{CUSTOM_NS}travelCompanion", "label": "travelCompanion"},
    "traveled_with": {"uri": f"{CUSTOM_NS}travelCompanion", "label": "travelCompanion"},
    "pet_breed": {"uri": f"{CUSTOM_NS}petBreed", "label": "petBreed"},
    "pet_age": {"uri": f"{CUSTOM_NS}petAge", "label": "petAge"},
    "pet_personality": {"uri": f"{CUSTOM_NS}petPersonality", "label": "petPersonality"},
    "adopted_pet": {"uri": f"{CUSTOM_NS}adoptedPet", "label": "adoptedPet"},
    "adopted_pet_date": {"uri": f"{CUSTOM_NS}adoptedPet", "label": "adoptedPet"},
    "vehicle_make": {"uri": f"{CUSTOM_NS}vehicleMake", "label": "vehicleMake"},
    "car_make": {"uri": f"{CUSTOM_NS}vehicleMake", "label": "vehicleMake"},
    "vehicle_model": {"uri": f"{CUSTOM_NS}vehicleModel", "label": "vehicleModel"},
    "car_model": {"uri": f"{CUSTOM_NS}vehicleModel", "label": "vehicleModel"},
    "owns_bike": {"uri": f"{CUSTOM_NS}ownsBike", "label": "ownsBike"},
    "has_bike": {"uri": f"{CUSTOM_NS}ownsBike", "label": "ownsBike"},
    "drivers_license": {"uri": f"{CUSTOM_NS}driversLicense", "label": "driversLicense"},
    "has_license": {"uri": f"{CUSTOM_NS}driversLicense", "label": "driversLicense"},
    "collects": {"uri": f"{CUSTOM_NS}collects", "label": "collects"},
    "has_collection": {"uri": f"{CUSTOM_NS}collection", "label": "collection"},
    "valued_possession": {"uri": f"{CUSTOM_NS}valuedPossession", "label": "valuedPossession"},
    "prized_possession": {"uri": f"{CUSTOM_NS}valuedPossession", "label": "valuedPossession"},
    "owns_property": {"uri": f"{CUSTOM_NS}ownsProperty", "label": "ownsProperty"},
    "real_estate": {"uri": f"{CUSTOM_NS}ownsProperty", "label": "ownsProperty"},
    "denomination": {"uri": f"{CUSTOM_NS}denomination", "label": "denomination"},
    "religious_denomination": {"uri": f"{CUSTOM_NS}denomination", "label": "denomination"},
    "religiosity": {"uri": f"{CUSTOM_NS}religiosity", "label": "religiosity"},
    "how_religious": {"uri": f"{CUSTOM_NS}religiosity", "label": "religiosity"},
    "religious_community": {"uri": f"{CUSTOM_NS}religiousCommunity", "label": "religiousCommunity"},
    "church_community": {"uri": f"{CUSTOM_NS}religiousCommunity", "label": "religiousCommunity"},
    "life_philosophy": {"uri": f"{CUSTOM_NS}lifePhilosophy", "label": "lifePhilosophy"},
    "philosophy_of_life": {"uri": f"{CUSTOM_NS}lifePhilosophy", "label": "lifePhilosophy"},
    "ethical_framework": {"uri": f"{CUSTOM_NS}ethicalFramework", "label": "ethicalFramework"},
    "ethics": {"uri": f"{CUSTOM_NS}ethicalFramework", "label": "ethicalFramework"},
    "core_value": {"uri": f"{CUSTOM_NS}coreValue", "label": "coreValue"},
    "values": {"uri": f"{CUSTOM_NS}coreValue", "label": "coreValue"},
    "political_cause": {"uri": f"{CUSTOM_NS}politicalCause", "label": "politicalCause"},
    "supports_cause": {"uri": f"{CUSTOM_NS}politicalCause", "label": "politicalCause"},
    "activism": {"uri": f"{CUSTOM_NS}activism", "label": "activism"},
    "activist_for": {"uri": f"{CUSTOM_NS}activism", "label": "activism"},
    "voting_history": {"uri": f"{CUSTOM_NS}votingHistory", "label": "votingHistory"},
    "votes": {"uri": f"{CUSTOM_NS}votingHistory", "label": "votingHistory"},
    "community_involvement": {
        "uri": f"{CUSTOM_NS}communityInvolvement",
        "label": "communityInvolvement",
    },
    "involved_in_community": {
        "uri": f"{CUSTOM_NS}communityInvolvement",
        "label": "communityInvolvement",
    },
    "volunteer_role": {"uri": f"{CUSTOM_NS}volunteerRole", "label": "volunteerRole"},
    "volunteers_as": {"uri": f"{CUSTOM_NS}volunteerRole", "label": "volunteerRole"},
    "linkedin": {"uri": f"{CUSTOM_NS}linkedInProfile", "label": "linkedInProfile"},
    "linkedin_profile": {"uri": f"{CUSTOM_NS}linkedInProfile", "label": "linkedInProfile"},
    "personal_website": {"uri": f"{CUSTOM_NS}personalWebsite", "label": "personalWebsite"},
    "website": {"uri": f"{CUSTOM_NS}personalWebsite", "label": "personalWebsite"},
    "portfolio": {"uri": f"{CUSTOM_NS}portfolioSite", "label": "portfolioSite"},
    "portfolio_site": {"uri": f"{CUSTOM_NS}portfolioSite", "label": "portfolioSite"},
    "online_platform": {"uri": f"{CUSTOM_NS}onlinePlatform", "label": "onlinePlatform"},
    "uses_platform": {"uri": f"{CUSTOM_NS}onlinePlatform", "label": "onlinePlatform"},
    "cloud_service": {"uri": f"{CUSTOM_NS}cloudService", "label": "cloudService"},
    "uses_cloud": {"uri": f"{CUSTOM_NS}cloudService", "label": "cloudService"},
    "smart_home_device": {"uri": f"{CUSTOM_NS}smartHomeDevice", "label": "smartHomeDevice"},
    "has_smart_device": {"uri": f"{CUSTOM_NS}smartHomeDevice", "label": "smartHomeDevice"},
    "wearable_tech": {"uri": f"{CUSTOM_NS}wearableTech", "label": "wearableTech"},
    "wears_tech": {"uri": f"{CUSTOM_NS}wearableTech", "label": "wearableTech"},
    "tech_proficiency": {"uri": f"{CUSTOM_NS}techProficiency", "label": "techProficiency"},
    "tech_skill_level": {"uri": f"{CUSTOM_NS}techProficiency", "label": "techProficiency"},
    "productivity_system": {"uri": f"{CUSTOM_NS}productivitySystem", "label": "productivitySystem"},
    "uses_productivity": {"uri": f"{CUSTOM_NS}productivitySystem", "label": "productivitySystem"},
    "disliked_food": {"uri": f"{CUSTOM_NS}dislikedFood", "label": "dislikedFood"},
    "doesnt_like_food": {"uri": f"{CUSTOM_NS}dislikedFood", "label": "dislikedFood"},
    "beverage_preference": {"uri": f"{CUSTOM_NS}beveragePreference", "label": "beveragePreference"},
    "favorite_drink": {"uri": f"{CUSTOM_NS}beveragePreference", "label": "beveragePreference"},
    "cooking_skill": {"uri": f"{CUSTOM_NS}cookingSkill", "label": "cookingSkill"},
    "cooks": {"uri": f"{CUSTOM_NS}cookingSkill", "label": "cookingSkill"},
    "favorite_restaurant": {"uri": f"{CUSTOM_NS}favoriteRestaurant", "label": "favoriteRestaurant"},
    "likes_restaurant": {"uri": f"{CUSTOM_NS}favoriteRestaurant", "label": "favoriteRestaurant"},
    "color_preference": {"uri": f"{CUSTOM_NS}colorPreference", "label": "colorPreference"},
    "favorite_color": {"uri": f"{CUSTOM_NS}colorPreference", "label": "colorPreference"},
    "aesthetic_taste": {"uri": f"{CUSTOM_NS}aestheticTaste", "label": "aestheticTaste"},
    "aesthetic": {"uri": f"{CUSTOM_NS}aestheticTaste", "label": "aestheticTaste"},
    "bucket_list": {"uri": f"{CUSTOM_NS}bucketListItem", "label": "bucketListItem"},
    "bucket_list_item": {"uri": f"{CUSTOM_NS}bucketListItem", "label": "bucketListItem"},
    "personal_goal": {"uri": f"{CUSTOM_NS}personalGoal", "label": "personalGoal"},
    "life_goal": {"uri": f"{CUSTOM_NS}personalGoal", "label": "personalGoal"},
    "financial_goal": {"uri": f"{CUSTOM_NS}financialGoal", "label": "financialGoal"},
    "saving_for": {"uri": f"{CUSTOM_NS}financialGoal", "label": "financialGoal"},
    "availability": {"uri": f"{CUSTOM_NS}availability", "label": "availability"},
    "available_at": {"uri": f"{CUSTOM_NS}availability", "label": "availability"},
    "response_time": {"uri": f"{CUSTOM_NS}responseTime", "label": "responseTime"},
    "responds_within": {"uri": f"{CUSTOM_NS}responseTime", "label": "responseTime"},
    "evening_routine": {"uri": f"{CUSTOM_NS}eveningRoutine", "label": "eveningRoutine"},
    "night_routine": {"uri": f"{CUSTOM_NS}eveningRoutine", "label": "eveningRoutine"},
    "work_routine": {"uri": f"{CUSTOM_NS}workRoutine", "label": "workRoutine"},
    "work_schedule": {"uri": f"{CUSTOM_NS}workRoutine", "label": "workRoutine"},
    "commute_pattern": {"uri": f"{CUSTOM_NS}commutePattern", "label": "commutePattern"},
    "commutes": {"uri": f"{CUSTOM_NS}commutePattern", "label": "commutePattern"},
    "significant_transition": {
        "uri": f"{CUSTOM_NS}significantTransition",
        "label": "significantTransition",
    },
    "life_transition": {
        "uri": f"{CUSTOM_NS}significantTransition",
        "label": "significantTransition",
    },
}


def get_ontology_namespace(domain: str) -> str:
    """Get the primary ontology namespace for a fact domain.

    Args:
        domain: Fact domain (e.g., 'pets_animals', 'employment_current')

    Returns:
        Namespace identifier ('schema', 'foaf', 'custom', etc.)
    """
    return DOMAIN_TO_NAMESPACE.get(domain, "schema")


def map_relation_to_property(relation_type: str) -> dict[str, str] | None:
    """Map a relation type to an ontology property.

    Args:
        relation_type: Relation type from extracted fact

    Returns:
        Dictionary with 'uri' and 'label' keys, or None if not found
    """
    return RELATION_TO_PROPERTY.get(relation_type)


def validate_property_uri(uri: str) -> bool:
    """Validate that a URI is a known ontology property.

    Args:
        uri: Property URI to validate

    Returns:
        True if valid, False otherwise
    """
    from .vocabularies import ALL_PROPERTIES

    valid_uris = {prop.uri for prop in ALL_PROPERTIES}
    return uri in valid_uris


def get_property_for_domain_and_relation(domain: str, relation_type: str) -> dict[str, str] | None:
    """Get the appropriate ontology property for a domain and relation type.

    This is a convenience function that combines domain routing and relation mapping.

    Args:
        domain: Fact domain
        relation_type: Relation type

    Returns:
        Property dictionary with 'uri' and 'label', or None
    """
    prop = map_relation_to_property(relation_type)
    if prop:
        return prop

    namespace = get_ontology_namespace(domain)

    if namespace == "schema":
        return {"uri": f"{SCHEMA_NS}knowsAbout", "label": "knowsAbout"}
    elif namespace == "foaf":
        return {"uri": f"{FOAF_NS}interest", "label": "interest"}
    elif namespace == "custom":
        return {"uri": f"{CUSTOM_NS}habit", "label": "habit"}

    return None
