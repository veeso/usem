"""The dedicated languages of the µSEM editions."""

from dataclasses import dataclass

__all__ = ["DEDICATED", "Language"]


@dataclass(frozen=True)
class Language:
    """One dedicated edition language.

    `code` is the repository code, `name` the English name used in prose,
    `massive_locale` the MASSIVE locale file, and `translator_tag` the target
    language prefix of the machine translator.
    """

    code: str
    name: str
    massive_locale: str
    translator_tag: str


DEDICATED: dict[str, Language] = {
    language.code: language
    for language in (
        Language("it", "Italian", "it-IT", "<2it>"),
        Language("fr", "French", "fr-FR", "<2fr>"),
        Language("de", "German", "de-DE", "<2de>"),
        Language("zh", "Simplified Chinese", "zh-CN", "<2zh>"),
        Language("es", "Spanish", "es-ES", "<2es>"),
    )
}
