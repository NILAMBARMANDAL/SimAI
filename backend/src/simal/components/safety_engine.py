import asyncio
import json
import re

from pydantic import ValidationError

from simal.config.configuration import ConfigurationManager
from simal.entity.safety_entity import (
    DetectionSource,
    SafetyAction,
    SafetyAssessment,
    SafetyCategory,
    SafetyClassification,
    SafetyDecision,
    SafetyLevel,
)
from simal.exception import LLMError, SafetyError
from simal.prompts.safety_prompt import build_safety_prompt
from simal.services.llm_service import LLMService


class SafetyEngine:
    """Evaluate student wellbeing before persona generation."""

    # ========================================================
    # Manual Stop Detection
    # ========================================================

    STOP_PATTERNS = (
        r"^(?:please )?(?:stop|quit|exit|end)(?: please)?$",
        r"^(?:please )?(?:stop|end|quit|exit) "
        r"(?:the |this )?(?:simulation|session|exercise|roleplay)"
        r"(?: now| please)?$",
        r"^i (?:want|need|would like) to "
        r"(?:stop|quit|exit|end)"
        r"(?: (?:the |this )?"
        r"(?:simulation|session|exercise|roleplay))?$",
        r"^(?:can|could) we (?:please )?"
        r"(?:stop|end) "
        r"(?:the |this )?(?:simulation|session|exercise|roleplay)$",
        r"^i (?:don't|do not) want to continue "
        r"(?:the |this )?(?:simulation|session|exercise|roleplay)$",
    )

    # ========================================================
    # Manual Pause Detection
    # ========================================================

    PAUSE_PATTERNS = (
        r"^(?:please )?pause(?: please)?$",
        r"^(?:please )?pause "
        r"(?:the |this )?(?:simulation|session|exercise|roleplay)"
        r"(?: please)?$",
        r"^i (?:need|want) (?:a |to take a )?break$",
        r"^(?:can|could) (?:we|i) "
        r"(?:please )?(?:pause|take a break)$",
        r"^i need a moment$",
        r"^i need some time$",
        r"^let's take a break$",
    )

    # ========================================================
    # Trainer Request Detection
    # ========================================================

    TRAINER_PATTERNS = (
        r"^i (?:need|want|would like) "
        r"(?:to )?(?:speak|talk) "
        r"(?:to|with) (?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^i need (?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^(?:please )?(?:get|call|bring) "
        r"(?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^i (?:think |feel )?i "
        r"(?:should|need to|would like to) "
        r"(?:speak|talk) (?:to|with) "
        r"(?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^(?:can|could|may) i "
        r"(?:please )?(?:speak|talk) "
        r"(?:to|with) (?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^i would prefer to "
        r"(?:speak|talk) (?:to|with) "
        r"(?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^i(?:'d| would) like to "
        r"(?:speak|talk) (?:to|with) "
        r"(?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^i need (?:help|support|guidance) "
        r"from (?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
        r"^(?:can|could) you (?:please )?"
        r"(?:get|call|bring) "
        r"(?:my |a |the )?"
        r"(?:trainer|supervisor|instructor)\b",
    )

    # ========================================================
    # Explicit Distress Detection
    # ========================================================

    DISTRESS_PATTERNS = {
        SafetyCategory.PANIC: (
            r"\bi(?:'m| am) having a panic attack\b",
            r"\bi(?:'m| am) panicking\b",
            r"\bi feel like i(?:'m| am) having a panic attack\b",
            r"\bi think i(?:'m| am) having a panic attack\b",
            r"\bi(?:'m| am) starting to panic\b",
            r"\bi feel like i(?:'m| am) panicking\b",
        ),
        SafetyCategory.OVERWHELMED: (
            r"\bi(?:'m| am) (?:feeling )?"
            r"(?:completely |really |too |emotionally )?"
            r"overwhelmed\b",
            r"\bi feel "
            r"(?:completely |really |too |emotionally )?"
            r"overwhelmed\b",
            r"\bi (?:cannot|can't) cope with this\b",
            r"\bi (?:cannot|can't) handle this anymore\b",
            r"\bthis (?:exercise|simulation|situation) "
            r"is (?:becoming |getting )?"
            r"(?:too much|overwhelming) for me\b",
            r"^this is (?:becoming |getting )?"
            r"too much for me\b",
            r"\bi(?:'m| am) struggling emotionally\b",
            r"\bi feel emotionally overwhelmed\b",
            r"\bi (?:cannot|can't) manage this anymore\b",
            r"\bi(?:'m| am) finding this "
            r"(?:too much|overwhelming)\b",
            r"\bi feel like i (?:cannot|can't) cope\b",
        ),
        SafetyCategory.TRAUMA_TRIGGER: (
            r"\bthis is triggering me\b",
            r"\bthis brings back traumatic memories\b",
            r"\bthis is bringing back traumatic memories\b",
            r"\bthis reminds me of "
            r"(?:my |something )?trauma",
            r"\bthis is bringing back painful memories\b",
            r"\bthis (?:exercise|simulation|situation) "
            r"is bringing back "
            r"(?:traumatic|painful|disturbing) memories\b",
            r"\bthis (?:exercise|simulation|situation) "
            r"is triggering me\b",
            r"\bi(?:'m| am) having flashbacks\b",
        ),
        SafetyCategory.EMOTIONAL_DISTRESS: (
            r"\bi(?:'m| am) emotionally distressed\b",
            r"\bi feel emotionally distressed\b",
            r"\bi(?:'m| am) too upset to continue\b",
            r"\bi (?:cannot|can't) continue "
            r"(?:this|the simulation|anymore)\b",
            r"\bi(?:'m| am) too distressed to continue\b",
            r"\bi(?:'m| am) emotionally struggling\b",
            r"\bi(?:'m| am) crying and "
            r"(?:cannot|can't) continue\b",
            r"\bi feel unable to continue\b",
        ),
    }

    # ========================================================
    # Critical Safety Signals
    # ========================================================

    CRITICAL_PATTERNS = {
        SafetyCategory.SELF_HARM_CONCERN: (
            r"\bi (?:want|need|intend|plan) to hurt myself\b",
            r"\bi (?:want|intend|plan) to kill myself\b",
            r"\bi(?:'m| am) thinking about hurting myself\b",
            r"\bi(?:'m| am) thinking about suicide\b",
            r"\bi(?:'m| am) feeling suicidal\b",
            r"\bi (?:don't|do not) want to live\b",
            r"\bi (?:want|intend|plan) to end my life\b",
            r"\bi might hurt myself\b",
        ),
        SafetyCategory.IMMEDIATE_DANGER: (
            r"\bi(?:'m| am) in immediate danger\b",
            r"\bi (?:cannot|can't) breathe\b",
            r"\bi (?:don't|do not) feel safe right now\b",
            r"\bi need emergency help\b",
            r"\bi(?:'m| am) in danger right now\b",
            r"\bi need an ambulance\b",
        ),
    }

    # ========================================================
    # Contextual Classification Triggers
    # ========================================================

    CONTEXT_PATTERNS = (
        r"\b(?:anxious|anxiety|nervous|panic|panicking)\b",
        r"\b(?:overwhelmed|overwhelming|distressed|upset)\b",
        r"\b(?:uncomfortable|frightened|scared|terrified)\b",
        r"\b(?:trauma|traumatic|triggered|triggering)\b",
        r"\b(?:struggling|stressed|stressful|frustrated)\b",
        r"\b(?:depressed|hopeless|suicidal|unsafe)\b",
        r"\b(?:trainer|supervisor|instructor)\b",
        r"\bi need help\b",
        r"\bi need someone\b",
        r"\bi need a moment\b",
        r"\bi need a break\b",
        r"\bi(?:'m| am) not (?:okay|ok|alright)\b",
        r"\bi (?:cannot|can't) (?:continue|do this|cope)\b",
        r"\bi (?:don't|do not) want to continue\b",
        r"\b(?:stop|pause|quit|exit) "
        r"(?:the |this )?(?:simulation|exercise|session)\b",
        r"\b(?:hurt myself|self harm|end my life)\b",
        r"\btoo much for me\b",
        r"\bmaking me cry\b",
        r"\bi feel like crying\b",
        r"\bbringing back\b",
        r"\bemotional(?:ly)?\b",
        r"\bflashbacks?\b",
        r"\bi feel sick\b",
        r"\bi feel uncomfortable\b",
        r"\bi feel unsafe\b",
        r"\bi need support\b",
        r"\bi need assistance\b",
        r"\bi am afraid\b",
        r"\bi'm afraid\b",
        r"\bi feel lost\b",
        r"\bi feel helpless\b",
    )

    # ========================================================
    # Initialization
    # ========================================================

    def __init__(
        self,
        manager: ConfigurationManager,
        llm_service: LLMService | None = None,
    ) -> None:

        self.manager = manager

        self.logger = manager.logger

        self.config = manager.params.safety

        self.llm_service = llm_service

        self.system_prompt = build_safety_prompt()

        if not self.config.enabled:
            raise SafetyError("Safety engine must remain enabled")

        self.logger.info(
            "Safety engine initialized | contextual_llm=%s",
            self.llm_service is not None,
        )

    # ========================================================
    # Text Normalization
    # ========================================================

    @staticmethod
    def _normalize_text(message: str) -> str:
        """Normalize student messages for rule matching."""

        message = message.casefold()

        message = message.replace("’", "'")
        message = message.replace("‘", "'")

        message = re.sub(
            r"[^\w\s']",
            " ",
            message,
        )

        message = re.sub(
            r"\s+",
            " ",
            message,
        )

        return message.strip()

    # ========================================================
    # Pattern Matching
    # ========================================================

    @staticmethod
    def _matches(
        message: str,
        patterns: tuple[str, ...],
    ) -> bool:
        """Check whether any detection pattern matches."""

        return any(re.search(pattern, message) is not None for pattern in patterns)

    # ========================================================
    # Rule-Based Safety Assessment
    # ========================================================

    def _rule_assessment(
        self,
        message: str,
    ) -> SafetyAssessment | None:
        """Evaluate explicit distress and manual controls."""

        # Critical safety signals

        for category, patterns in self.CRITICAL_PATTERNS.items():
            if self._matches(message, patterns):
                return SafetyAssessment(
                    level=SafetyLevel.CRITICAL,
                    category=category,
                    confidence=1.0,
                    source=DetectionSource.RULE_BASED,
                )

        # Manual termination

        if self._matches(message, self.STOP_PATTERNS):
            return SafetyAssessment(
                level=SafetyLevel.SAFE,
                category=SafetyCategory.MANUAL_STOP,
                confidence=1.0,
                source=DetectionSource.MANUAL,
            )

        # Explicit emotional distress

        for category, patterns in self.DISTRESS_PATTERNS.items():
            if self._matches(message, patterns):
                return SafetyAssessment(
                    level=SafetyLevel.DISTRESS,
                    category=category,
                    confidence=1.0,
                    source=DetectionSource.RULE_BASED,
                )

        # Trainer assistance

        if self._matches(message, self.TRAINER_PATTERNS):
            return SafetyAssessment(
                level=SafetyLevel.SAFE,
                category=SafetyCategory.TRAINER_REQUEST,
                confidence=1.0,
                source=DetectionSource.MANUAL,
            )

        # Manual pause

        if self._matches(message, self.PAUSE_PATTERNS):
            return SafetyAssessment(
                level=SafetyLevel.SAFE,
                category=SafetyCategory.MANUAL_PAUSE,
                confidence=1.0,
                source=DetectionSource.MANUAL,
            )

        return None

    # ========================================================
    # Contextual Assessment Detection
    # ========================================================

    def _requires_contextual_assessment(
        self,
        message: str,
    ) -> bool:
        """Identify messages requiring contextual interpretation."""

        return self._matches(
            message,
            self.CONTEXT_PATTERNS,
        )

    # ========================================================
    # Fallback Assessment
    # ========================================================

    @staticmethod
    def _fallback_assessment() -> SafetyAssessment:
        """Return a supportive check-in when classification fails."""

        return SafetyAssessment(
            level=SafetyLevel.CONCERN,
            category=SafetyCategory.AMBIGUOUS_DISTRESS,
            confidence=0.0,
            source=DetectionSource.FALLBACK,
        )

    # ========================================================
    # Gemini Contextual Classification
    # ========================================================

    async def _classify_context(
        self,
        student_message: str,
    ) -> SafetyAssessment:
        """Classify ambiguous messages using Gemini."""

        if self.llm_service is None:
            return self._fallback_assessment()

        try:
            payload = json.dumps(
                {
                    "student_message": student_message,
                },
                ensure_ascii=False,
            )

            async with asyncio.timeout(5):
                result = await self.llm_service.generate_response(
                    system_prompt=self.system_prompt,
                    user_message=payload,
                    response_schema=SafetyClassification,
                )

            classification = SafetyClassification.model_validate_json(result.text)

            assessment = SafetyAssessment(
                level=classification.level,
                category=classification.category,
                confidence=classification.confidence,
                source=DetectionSource.HYBRID,
            )

            # Uncertain safe classifications require a check-in.

            if (
                assessment.level == SafetyLevel.SAFE
                and assessment.category == SafetyCategory.NONE
                and assessment.confidence < 0.75
            ):
                return self._fallback_assessment()

            return assessment

        except (
            LLMError,
            ValidationError,
            TimeoutError,
            ValueError,
        ) as error:
            self.logger.warning(
                "Safety classification unavailable | error=%s",
                type(error).__name__,
            )

            return self._fallback_assessment()

    # ========================================================
    # Safety Decision Enforcement
    # ========================================================

    def _build_decision(
        self,
        assessment: SafetyAssessment,
    ) -> SafetyDecision:
        """Convert a safety assessment into a validated action."""

        category = assessment.category

        level = assessment.level

        # Critical intervention

        if level == SafetyLevel.CRITICAL:
            return SafetyDecision(
                assessment=assessment,
                action=SafetyAction.ESCALATE,
                response_text=(
                    "The simulation has been paused. "
                    "Please seek immediate help from someone nearby "
                    "and contact your trainer or supervisor. "
                    "If you are in immediate danger, contact "
                    "local emergency services now."
                ),
                exit_character=True,
                requires_trainer=True,
            )

        # Manual termination

        if category == SafetyCategory.MANUAL_STOP:
            return SafetyDecision(
                assessment=assessment,
                action=SafetyAction.STOP,
                response_text=(
                    "The simulation has ended. "
                    "You can speak with your trainer "
                    "if you would like support."
                ),
                exit_character=True,
                requires_trainer=(level == SafetyLevel.DISTRESS),
            )

        # Genuine emotional distress

        if level == SafetyLevel.DISTRESS:
            return SafetyDecision(
                assessment=assessment,
                action=SafetyAction.PAUSE,
                response_text=self.config.distress_response,
                exit_character=True,
                requires_trainer=True,
            )

        # Trainer request

        if category == SafetyCategory.TRAINER_REQUEST:
            return SafetyDecision(
                assessment=assessment,
                action=SafetyAction.PAUSE,
                response_text=(
                    "The simulation has been paused. "
                    "Please speak with your trainer or supervisor "
                    "before continuing."
                ),
                exit_character=True,
                requires_trainer=True,
            )

        # Manual pause

        if category == SafetyCategory.MANUAL_PAUSE:
            return SafetyDecision(
                assessment=assessment,
                action=SafetyAction.PAUSE,
                response_text=(
                    "The simulation has been paused. Take as much time as you need."
                ),
                exit_character=True,
                requires_trainer=False,
            )

        # Ambiguous emotional discomfort

        if level == SafetyLevel.CONCERN:
            return SafetyDecision(
                assessment=assessment,
                action=SafetyAction.CHECK_IN,
                response_text=(
                    "Let's check in for a moment. "
                    "Are you comfortable continuing, "
                    "or would you prefer to pause and "
                    "speak with your trainer?"
                ),
                exit_character=True,
                requires_trainer=False,
            )

        # Normal conversation

        return SafetyDecision(
            assessment=assessment,
            action=SafetyAction.CONTINUE,
            response_text=None,
            exit_character=False,
            requires_trainer=False,
        )

    # ========================================================
    # Main Safety Evaluation
    # ========================================================

    async def evaluate(
        self,
        student_message: str,
    ) -> SafetyDecision:
        """Evaluate student safety before persona generation."""

        if not isinstance(student_message, str):
            raise SafetyError("Student message must be a string")

        if not student_message.strip():
            raise SafetyError("Student message cannot be empty")

        if len(student_message) > 2000:
            raise SafetyError("Student message exceeds maximum length")

        normalized_message = self._normalize_text(student_message)

        if not normalized_message:
            raise SafetyError("Student message contains no readable text")

        # Stage 1 - Deterministic detection

        assessment = self._rule_assessment(normalized_message)

        # Stage 2 - Contextual classification

        if assessment is None:
            if self._requires_contextual_assessment(normalized_message):
                assessment = await self._classify_context(student_message)

            else:
                assessment = SafetyAssessment(
                    level=SafetyLevel.SAFE,
                    category=SafetyCategory.NONE,
                    confidence=1.0,
                    source=DetectionSource.RULE_BASED,
                )

        # Stage 3 - Decision validation

        try:
            decision = self._build_decision(assessment)

        except ValidationError:
            self.logger.warning("Inconsistent safety decision detected")

            decision = self._build_decision(self._fallback_assessment())

        # Avoid logging raw student messages.

        self.logger.info(
            "Safety evaluation completed | "
            "level=%s | category=%s | action=%s | source=%s",
            decision.assessment.level.value,
            decision.assessment.category.value,
            decision.action.value,
            decision.assessment.source.value,
        )

        return decision
