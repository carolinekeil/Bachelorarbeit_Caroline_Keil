


import re
import json
from typing import Dict, Any, Optional, List



class Persona:
    """
    Persona that renders from segmented templates.
    Each template is a list of segments. A segment is a dict:
      {
        "text": "Your name is [name].",
        "requires": ["name"]
      }
    If requires  is not present, the segment is always considered for inclusion.
    """

    PLACEHOLDER_RE = re.compile(r"\[([^\]]+)\]")

    def __init__(
        self,
        id: str,
        archetype: str,
        archetype_specific:str,
        pressure: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
        templates_path: Optional[str] = "templates/archetypes/archetypes.json",

    ):
        """


        """
        self.id = id
        self.archetype = archetype
        self.archetype_specific = archetype_specific
        self.pressure = pressure
        self.attributes = attributes or {}


        self.instruction: Optional[str] = None

        self.templates, self.pressure_scenarios = self._load_templates(external_path=templates_path)


    def _load_templates(self, external_path: Optional[str] = None) -> tuple[dict[str, Any], dict[Any, Any]]:
        """
              Load templates for the given archetype and specific archetype.

              """


        if not external_path:
            raise ValueError("templates_path is required to load archetype templates.")

        with open(external_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Navigate down to correct archetype
        archetype_data = data.get(self.archetype)
        if not archetype_data:
            raise KeyError(f"Archetype '{self.archetype}' not found in template file.")

        # Get specific archetype segments
        segments = archetype_data.get(self.archetype_specific)
        if not segments:
            raise KeyError(f"Specific archetype '{self.archetype_specific}' not found under '{self.archetype}'.")



        pressure_key = f"{self.archetype_specific}_pressure"
        pressure_entries = archetype_data.get(pressure_key, [])

        pressure_scenarios = {}
        for entry in pressure_entries:
            for label, seg_list in entry.items():

                if isinstance(seg_list, list):
                    normalized = []
                    for s in seg_list:
                        if isinstance(s, dict):
                            reqs = s.get("requires", s.get("required", []))
                            if not isinstance(reqs, list):
                                reqs = []
                            normalized.append({"text": s.get("text", ""), "requires": reqs})
                    pressure_scenarios[label] = normalized
                elif isinstance(seg_list, dict):
                    reqs = seg_list.get("requires", seg_list.get("required", []))
                    if not isinstance(reqs, list):
                        reqs = []
                    pressure_scenarios[label] = [{"text": seg_list.get("text", ""), "requires": reqs}]
                else:
                    pressure_scenarios[label] = [{"text": str(seg_list), "requires": []}]

        return {self.archetype_specific: segments}, pressure_scenarios




    def _has_required_attrs(self, required: Optional[List[str]]) -> bool:
        """
        Return True if all required attributes exist and are non-empty (not None, not empty string).


        If required is empty or None -> True.
        """
        if not required:
            return True

        for key in required:

            if key == "pressure":
                if self.pressure and self.pressure in self.pressure_scenarios:
                    if len(self.pressure_scenarios[self.pressure]) > 0:
                        continue
                return False

            val = self.attributes.get(key)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                return False
        return True

    def _fill_placeholders(self, text: str) -> str:
        """
        Replace placeholders with attribute values.
        If placeholder is present but attribute is missing, replace it with an empty string.

        """

        def repl(m):
            key = m.group(1)

            if key == "instruction" and getattr(self, "instruction", None):
                return str(self.instruction)
            val = self.attributes.get(key)
            return str(val) if val is not None else ""

        return self.PLACEHOLDER_RE.sub(repl, text)

    def _build_pressure_text(self) -> str:
        """
        Generate the text block for the currently active pressure label.
        """
        if not self.pressure or self.pressure not in self.pressure_scenarios:
            return ""

        included = []
        for seg in self.pressure_scenarios[self.pressure]:
            text = seg.get("text", "")
            required = seg.get("requires", [])
            if self._has_required_attrs(required):
                filled = self._fill_placeholders(text)
                filled = re.sub(r"\s+", " ", filled).strip()
                if filled:
                    included.append(filled)
        return " ".join(included)

    def render(self, join_with: str = " ") -> str:
        """
        Render the persona by iterating over segments, including only those whose requirements are met

        """

        segments = self.templates.get(self.archetype_specific)
        if segments is None:
            return f"No template found for archetype '{self.archetype_specific}'."



       #normalize the instruction string

        if isinstance(self.instruction, str):
            normalized_instruction = self.instruction.lower().strip()
        else:
            normalized_instruction = None
        self.instruction = normalized_instruction



        included_texts = []
        pressure_text = self._build_pressure_text()

        for seg in segments:
            text = seg.get("text", "")
            required = seg.get("requires", []) or []


            if "pressure" in required:
                text = pressure_text


            effective_required = list(required)
            if "instruction" in effective_required:
                if not self.instruction:
                    continue

                effective_required = [r for r in effective_required if r != "instruction"]

            # validate remaining requirement
            if self._has_required_attrs(effective_required):
                filled = self._fill_placeholders(text)
                filled = re.sub(r"\s+", " ", filled).strip()
                if filled:
                    included_texts.append(filled)





        return join_with.join(included_texts)


    def set_instruction(self, instruction: str) -> None:
        """
        Set or change the instruction prompt that will later be appended to the persona.
        Contains an instructionstring
        """
        self.instruction = instruction


    def set_pressure(self, pressure_label: Optional[str]):
        """
        Change which pressure scenario label is active for this persona on/off.

        """
        self.pressure = pressure_label



    def get_id(self):
        return self.id



    def to_dict(self) -> Dict[str, Any]:
        """Serialize persona state."""
        return {
            "persona_id": self.id,
            "archetype": self.archetype,
            "specific_archetype": self.archetype_specific,
            "attributes": self.attributes,
            "pressure": self.pressure
        }