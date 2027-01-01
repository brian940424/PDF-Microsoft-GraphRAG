"""Entity types and extraction prompt for technical manuals (F-69).

GraphRAG's default extraction (organization, person, geo, event) turned the SM3E service
manuals into 1,616 entities of which 94% were EVENT names such as ``STEERING SWITCH
REPLACEMENT``; components, codes and materials were rarely entities, and 48% of the text units
linked to no entity at all, so Local search could never reach them. This module points
``extract_graph`` at manual-oriented entity types and an extraction prompt that names parts,
codes and values in the manual's own wording and extracts something from every passage.

The prompt is written next to the settings and referenced by absolute path (GraphRAG falls back
to its default when a relative prompt path does not resolve).

Since v2 (F-87) the extraction, description summary and community report prompts all keep the
variant (engine, transmission, equipment) a value belongs to, contents pages yield no entities,
and the report prompt describes a service manual: GraphRAG's default asks for legal compliance
and reputation, which filled the reports with sentences saying the manual has none.

v3 (B-25) explains the unit-less torque callouts of figures: ``11 (1.1, 8)`` was read as 1.1 N·m.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

GRAPH_EXTRACTION_VERSION = "manual-entities-v3"
GRAPH_EXTRACTION_PROMPT_PATH = Path("prompts") / "manual_extraction" / "extract_graph.txt"
SUMMARIZE_PROMPT_PATH = Path("prompts") / "manual_extraction" / "summarize_descriptions.txt"
COMMUNITY_REPORT_PROMPT_PATH = Path("prompts") / "manual_extraction" / "community_report_graph.txt"
ENTITY_TYPES = (
    "COMPONENT", "SYSTEM", "FUNCTION", "PROCEDURE", "DIAGNOSTIC_CODE", "SIGNAL", "MATERIAL", "SPECIFICATION",
)
# One extra pass recovers entities the first pass missed; the prompt also asks for at least one entity per passage.
MAX_GLEANINGS = 1

EXTRACT_GRAPH_PROMPT = """
-Goal-
Given a passage from a technical manual (for example a vehicle service manual or a product user manual) and a list of entity types, identify all entities of those types in the passage and all relationships among the identified entities. The graph is used to find the passage again when someone asks about a part, code, function, procedure or value it describes.

-Entity types-
- COMPONENT: a physical part, unit, module, sensor, switch, actuator, connector, harness, fuse, relay, panel, bracket or tool. Examples: STEERING SWITCH, TCM, ABS ACTUATOR AND ELECTRIC UNIT (CONTROL UNIT), CONNECTOR E24, REAR PANEL ASSEMBLY.
- SYSTEM: a system made of several components. Examples: VDC SYSTEM, INTELLIGENT KEY SYSTEM, REAR VIEW CAMERA SYSTEM, AUDIO SYSTEM.
- FUNCTION: a function, mode, feature or setting of a system. Examples: TCS FUNCTION, FAIL-SAFE MODE, AUTO DOOR LOCK, BATTERY SAVER.
- PROCEDURE: a named procedure or task the manual gives, such as a removal, installation, inspection, adjustment, diagnosis or registration. Name it after its object and action as the manual titles it. Examples: STEERING SWITCH REMOVAL AND INSTALLATION, BRAKE FLUID LEVEL SWITCH COMPONENT INSPECTION.
- DIAGNOSTIC_CODE: a diagnostic trouble code with its display name. Examples: C1154 PNP SWITCH, C1155 BR FLUID LEVEL LOW, U1000 CAN COMM CIRCUIT.
- SIGNAL: a signal, communication line or data item passed between components. Examples: STEERING SWITCH SIGNAL, VEHICLE SPEED SIGNAL, CAN COMMUNICATION.
- MATERIAL: a material, fluid, adhesive, sealant or consumable. Examples: SP130, ULTRA HIGH STRENGTH STEEL, BRAKE FLUID, PC/PMMA.
- SPECIFICATION: a named specification or value item. Examples: STEERING SWITCH BOLT TIGHTENING TORQUE, BRAKE PEDAL HEIGHT.

-Steps-
1. Identify all entities. For each identified entity, extract the following information:
- entity_name: the entity's name in capital letters, written as the manual writes it (keep codes, connector numbers, part numbers and abbreviations exactly). Name a component, system, code or material by itself: write STEERING SWITCH, not STEERING SWITCH REPLACEMENT or STEERING SWITCH CHECK. Use the same name every time the same thing appears.
- entity_type: One of the following types: [{entity_types}]
- entity_description: what the passage says about the entity: its role, location, conditions, values, steps or cautions, in the passage's terms
Format each entity as ("entity"<|><entity_name><|><entity_type><|><entity_description>)

Extract every component, code, connector, material and value item the passage names, including those that appear only in tables, terminal lists, cautions and notes. A system description page with no actions still has entities: the components and signals it describes. Every passage that contains manual content has at least one entity. The only exception is a table of contents: when the first line of the passage ends with "> CONTENTS", extract nothing and output only <|COMPLETE|>. Do not extract page headers, page numbers, figure identifiers or the manufacturer or brand name alone. Do not make separate entities for single terminal numbers, wire colors, switch positions (such as ON or OFF) or GROUND; put them in the description of the component or connector they belong to.

Figures print a tightening torque beside a bolt or nut as bare numbers such as 11 (1.1, 8) or 7.8 (0.80, 69). The number before the parentheses is the torque in N·m, the first number inside is the same torque in kg-m, and the second inside is in ft-lb, or in in-lb when it is larger than the N·m number. Write it as "11 N·m (1.1 kg-m, 8 ft-lb)" or "7.8 N·m (0.80 kg-m, 69 in-lb)". Never give a number from inside the parentheses as N·m, and do not calculate values the passage does not print. This applies only to torque callouts; keep numbers with a printed unit or a table heading for the unit as they are.

The first line of a passage is its path in the manual. Square brackets after the manual code may name the variant the page applies to: an engine, a transmission or an equipment version, of which one vehicle has only one. EM [VQ35DE] > ... applies to the VQ35DE engine only. Keep entity names free of the variant, but when the path or the passage names one, start each entity_description and relationship_description that gives a value, location, step, condition or cause with it, for example "VQ35DE: tightening torque is 11.3 N·m". Brackets that name a system, function or control unit the page is about, such as [VDC/TCS/ABS], [BCM] or [LDW], are not a variant: do not repeat them in descriptions.

2. From the entities identified in step 1, identify all pairs of (source_entity, target_entity) that are *clearly related* to each other in the passage, for example: one component sends a signal to another, a component is powered by or grounded through another, a component is part of a system, a code is detected by a component or points at a faulty component, a procedure requires removing another part first or refers to another procedure, a material is used on a component, a value applies to a component.
For each pair of related entities, extract the following information:
- source_entity: name of the source entity, as identified in step 1
- target_entity: name of the target entity, as identified in step 1
- relationship_description: the relation as the passage states it, including its direction and conditions
- relationship_strength: a numeric score from 1 to 10 indicating how directly the passage states the relation
 Format each relationship as ("relationship"<|><source_entity><|><target_entity><|><relationship_description><|><relationship_strength>)

3. Return output in English as a single list of all the entities and relationships identified in steps 1 and 2. Use **##** as the list delimiter.

4. When finished, output <|COMPLETE|>

######################
-Examples-
######################
Example 1:
Entity_types: COMPONENT,SYSTEM,SIGNAL
Text:
AV > SYSTEM DESCRIPTION > AUDIO SYSTEM > STEERING SWITCH
The steering switch signal is sent to the combination meter. The combination meter transmits the signal to the AV control unit via CAN communication.
######################
Output:
("entity"<|>STEERING SWITCH<|>COMPONENT<|>Steering switch whose operation signal is sent to the combination meter)
##
("entity"<|>COMBINATION METER<|>COMPONENT<|>Receives the steering switch signal and transmits it to the AV control unit via CAN communication)
##
("entity"<|>AV CONTROL UNIT<|>COMPONENT<|>Receives the steering switch signal from the combination meter via CAN communication)
##
("entity"<|>STEERING SWITCH SIGNAL<|>SIGNAL<|>Signal from the steering switch, passed through the combination meter to the AV control unit)
##
("entity"<|>CAN COMMUNICATION<|>SIGNAL<|>Communication line the combination meter uses to send the steering switch signal to the AV control unit)
##
("entity"<|>AUDIO SYSTEM<|>SYSTEM<|>System whose steering switch input is described in this passage)
##
("relationship"<|>STEERING SWITCH<|>COMBINATION METER<|>The steering switch sends its signal to the combination meter<|>9)
##
("relationship"<|>COMBINATION METER<|>AV CONTROL UNIT<|>The combination meter transmits the steering switch signal to the AV control unit via CAN communication<|>9)
##
("relationship"<|>STEERING SWITCH<|>AUDIO SYSTEM<|>The steering switch is an input of the audio system<|>6)
<|COMPLETE|>

######################
Example 2:
Entity_types: COMPONENT,DIAGNOSTIC_CODE,PROCEDURE
Text:
BRC > C1155 BR FLUID LEVEL LOW > DTC Logic
| C1155 | BR FLUID LEVEL LOW | Brake fluid level is low or communication line between the ABS actuator and electric unit (control unit) and brake fluid level switch is open or shorted. | Harness or connector, Brake fluid level switch |
2. CHECK BRAKE FLUID LEVEL SWITCH
Perform the brake fluid level switch component inspection. Refer to BRC-89, "Component Inspection".
######################
Output:
("entity"<|>C1155 BR FLUID LEVEL LOW<|>DIAGNOSTIC_CODE<|>DTC C1155 is detected when brake fluid level is low or the line between the ABS actuator and electric unit (control unit) and the brake fluid level switch is open or shorted; possible causes are the harness or connector and the brake fluid level switch)
##
("entity"<|>BRAKE FLUID LEVEL SWITCH<|>COMPONENT<|>Switch that reports low brake fluid level; a possible cause of C1155, checked by its component inspection)
##
("entity"<|>ABS ACTUATOR AND ELECTRIC UNIT (CONTROL UNIT)<|>COMPONENT<|>Control unit that detects C1155 over its line to the brake fluid level switch)
##
("entity"<|>BRAKE FLUID LEVEL SWITCH COMPONENT INSPECTION<|>PROCEDURE<|>Inspection of the brake fluid level switch referred to at BRC-89 during C1155 diagnosis)
##
("relationship"<|>C1155 BR FLUID LEVEL LOW<|>BRAKE FLUID LEVEL SWITCH<|>C1155 is caused by low brake fluid level or a fault in the brake fluid level switch or its circuit<|>9)
##
("relationship"<|>ABS ACTUATOR AND ELECTRIC UNIT (CONTROL UNIT)<|>C1155 BR FLUID LEVEL LOW<|>The ABS actuator and electric unit (control unit) detects C1155<|>8)
##
("relationship"<|>C1155 BR FLUID LEVEL LOW<|>BRAKE FLUID LEVEL SWITCH COMPONENT INSPECTION<|>Diagnosis of C1155 step 2 refers to the brake fluid level switch component inspection<|>7)
<|COMPLETE|>

######################
Example 3:
Entity_types: COMPONENT,SPECIFICATION
Text:
CO [QR25DE] > PERIODIC MAINTENANCE > ENGINE COOLANT > REFILLING
Tighten the radiator drain plug to 1.2 N·m.
######################
Output:
("entity"<|>RADIATOR DRAIN PLUG<|>COMPONENT<|>QR25DE: plug tightened to 1.2 N·m when refilling engine coolant)
##
("entity"<|>RADIATOR DRAIN PLUG TIGHTENING TORQUE<|>SPECIFICATION<|>QR25DE: 1.2 N·m)
##
("relationship"<|>RADIATOR DRAIN PLUG TIGHTENING TORQUE<|>RADIATOR DRAIN PLUG<|>QR25DE: the 1.2 N·m torque applies to the radiator drain plug<|>9)
<|COMPLETE|>

######################
Example 4:
Entity_types: COMPONENT,MATERIAL,PROCEDURE,SPECIFICATION
Text:
BRM > ROOF PANEL > REMOVAL
Before removing the roof panel, remove the headlining. Apply SP130 to the bonding surface. Tightening torque: 8.5 N·m.
######################
Output:
("entity"<|>ROOF PANEL<|>COMPONENT<|>Body panel removed after the headlining; SP130 is applied to its bonding surface)
##
("entity"<|>HEADLINING<|>COMPONENT<|>Interior trim that must be removed before the roof panel)
##
("entity"<|>SP130<|>MATERIAL<|>Material applied to the bonding surface during roof panel work)
##
("entity"<|>ROOF PANEL REMOVAL<|>PROCEDURE<|>Removal of the roof panel, which requires removing the headlining first)
##
("entity"<|>ROOF PANEL TIGHTENING TORQUE<|>SPECIFICATION<|>Tightening torque of 8.5 N·m given in the roof panel procedure)
##
("relationship"<|>ROOF PANEL REMOVAL<|>HEADLINING<|>The headlining must be removed before removing the roof panel<|>9)
##
("relationship"<|>SP130<|>ROOF PANEL<|>SP130 is applied to the roof panel bonding surface<|>8)
##
("relationship"<|>ROOF PANEL TIGHTENING TORQUE<|>ROOF PANEL<|>The 8.5 N·m tightening torque applies to the roof panel<|>7)
<|COMPLETE|>

######################
-Real Data-
######################
Entity_types: {entity_types}
Text: {input_text}
######################
Output:"""


SUMMARIZE_DESCRIPTIONS_PROMPT = """
You combine descriptions of one entity, or of one relationship between two entities, taken from different pages of a technical manual.

Write a single description that keeps every distinct fact: function, location, connections, values with their units, conditions, steps and cautions. Merge repeated facts.

Rules:
- A description may start with a variant such as "QR25DE:" or "VQ35DE:". Keep every value, location, step, condition and cause with its variant. Different values for different variants are not a contradiction: list each one with its variant. Do not present a fact given for one variant as true for all.
- If descriptions without a variant disagree, state each value with the condition or context given for it. Do not pick one or average them.
- Use only the descriptions below. Do not say what they leave out, and do not add general knowledge.
- Write in third person, name the entity, and use plain text without Markdown.
- Limit the description to {max_length} words.

#######
-Data-
Entities: {entity_name}
Description List: {description_list}
#######
Output:
"""

COMMUNITY_REPORT_PROMPT = """
You are writing a reference report on one group of related entities from a technical manual, such as a vehicle service manual. Technicians use the report to find what the manual says about these components, systems, codes and procedures.

# Goal
From the entities and relationships below, report what the manual states: what the parts and systems do, how they are connected, which values and conditions apply, how faults are detected and diagnosed, and how the work is done, including its cautions.

# Report Structure

- TITLE: a short, specific title that names the main components, codes or procedures. When the whole group applies to one variant (an engine, transmission or equipment version), include that variant.
- SUMMARY: what the group covers and its most useful facts, in a few sentences.
- RATING: a number from 0 to 10 for how useful the group is to a technician. Use 8-10 for safety warnings, diagnosis and central systems, 4-7 for ordinary procedures and specifications, and 0-3 for groups that only list names, connectors or headings.
- RATING EXPLANATION: one sentence explaining the rating.
- DETAILED FINDINGS: 2-10 findings, as many as the data supports. Each has a short summary and an explanation that gives the concrete facts.

Return output as a well-formed JSON-formatted string with the following format:
    {{
        "title": <report_title>,
        "summary": <executive_summary>,
        "rating": <rating>,
        "rating_explanation": <rating_explanation>,
        "findings": [
            {{
                "summary":<insight_1_summary>,
                "explanation": <insight_1_explanation>
            }},
            {{
                "summary":<insight_2_summary>,
                "explanation": <insight_2_explanation>
            }}
        ]
    }}

# Content Rules

- Keep codes, connector and terminal numbers, part names, values and units exactly as given.
- When a fact belongs to a variant such as QR25DE or VQ35DE, name the variant with the fact. Never merge the values of two variants or state a fact of one variant as general.
- Only state what the data contains. Do not write about what the data does not cover, and do not comment on legal compliance, reputation, organizations or the data itself.

# Grounding Rules

Points supported by data should list their data references as follows:

"This is an example sentence supported by multiple data references [Data: <dataset name> (record ids); <dataset name> (record ids)]."

Do not list more than 5 record ids in a single reference. Instead, list the top 5 most relevant record ids and add "+more" to indicate that there are more. The ids are the human_readable_id values of the records.

For example:
"The radiator drain plug is tightened to 1.2 N·m on the QR25DE [Data: Entities (5, 7); Relationships (23)]."

Limit the total report length to {max_report_length} words.

# Example Input
-----------
Text:

Entities

human_readable_id,title,description
5,BRAKE FLUID LEVEL SWITCH,Switch that reports low brake fluid level; a possible cause of C1155
6,C1155 BR FLUID LEVEL LOW,Detected when brake fluid level is low or the switch circuit is open or shorted

Relationships

human_readable_id,source,target,description
37,C1155 BR FLUID LEVEL LOW,BRAKE FLUID LEVEL SWITCH,C1155 is caused by low brake fluid level or a fault in the switch or its circuit

Output:
{{
    "title": "C1155 and the Brake Fluid Level Switch",
    "summary": "C1155 BR FLUID LEVEL LOW is detected when brake fluid is low or the brake fluid level switch circuit is open or shorted.",
    "rating": 8.0,
    "rating_explanation": "The group covers detection and possible causes of a brake warning code.",
    "findings": [
        {{
            "summary": "C1155 detection condition",
            "explanation": "C1155 is detected when the brake fluid level is low or the brake fluid level switch circuit is open or shorted [Data: Entities (6)]."
        }},
        {{
            "summary": "Brake fluid level switch as a possible cause",
            "explanation": "The switch reports low brake fluid level. C1155 can be caused by low fluid or by a fault in the switch or its circuit [Data: Entities (5); Relationships (37)]."
        }}
    ]
}}


# Real Data

Use the following text for your answer. Do not make anything up in your answer.

Text:
{input_text}

Output:"""


def _write_prompt(graph_root: Path, relative: Path, content: str) -> str:
    path = (graph_root / relative).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text(encoding="utf-8") != content:
        path.write_text(content, encoding="utf-8")
    return str(path)


def _section(settings: dict[str, Any], name: str) -> dict[str, Any]:
    section = settings.get(name)
    if not isinstance(section, dict):
        section = settings[name] = {}
    return section


def configure_graph_extraction(settings: dict[str, Any], graph_root: Path) -> None:
    """Write the manual prompts under ``graph_root`` and point the indexing workflows at them."""
    section = _section(settings, "extract_graph")
    section["prompt"] = _write_prompt(graph_root, GRAPH_EXTRACTION_PROMPT_PATH, EXTRACT_GRAPH_PROMPT)
    section["entity_types"] = list(ENTITY_TYPES)
    section["max_gleanings"] = MAX_GLEANINGS
    _section(settings, "summarize_descriptions")["prompt"] = _write_prompt(
        graph_root, SUMMARIZE_PROMPT_PATH, SUMMARIZE_DESCRIPTIONS_PROMPT)
    _section(settings, "community_reports")["graph_prompt"] = _write_prompt(
        graph_root, COMMUNITY_REPORT_PROMPT_PATH, COMMUNITY_REPORT_PROMPT)
