"""Lossless lexical tokenization for source code and natural language."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Lexeme:
    """One lossless lexical unit."""

    kind: str
    text: str


_KEYWORDS: dict[str, frozenset[str]] = {
    "python": frozenset(
        """
        False None True and as assert async await break class continue def del
        elif else except finally for from global if import in is lambda nonlocal
        not or pass raise return try while with yield
        """.split()
    ),
    "javascript": frozenset(
        """
        async await break case catch class const continue debugger default delete
        do else export extends false finally for function if import in instanceof
        let new null return super switch this throw true try typeof var void while
        with yield
        """.split()
    ),
    "typescript": frozenset(
        """
        abstract any as asserts async await bigint boolean break case catch class
        const constructor continue debugger declare default delete do else enum
        export extends false finally for from function get if implements import
        in infer instanceof interface is keyof let module namespace never new null
        number object package private protected public readonly require return set
        static string super switch symbol this throw true try type typeof undefined
        unique unknown var void while with yield
        """.split()
    ),
    "java": frozenset(
        """
        abstract assert boolean break byte case catch char class const continue
        default do double else enum exports extends final finally float for if
        implements import instanceof int interface long module native new open
        opens package permits private protected provides public record requires
        return sealed short static strictfp super switch synchronized this throw
        throws to transient transitive try uses var void volatile while with yield
        true false null
        """.split()
    ),
    "cpp": frozenset(
        """
        alignas alignof and asm auto bitand bitor bool break case catch char
        class compl concept const consteval constexpr constinit const_cast
        continue co_await co_return co_yield decltype default delete do double
        dynamic_cast else enum explicit export extern false float for friend goto
        if inline int long mutable namespace new noexcept not not_eq nullptr
        operator or or_eq private protected public register reinterpret_cast
        requires return short signed sizeof static static_assert static_cast
        struct switch template this thread_local throw true try typedef typeid
        typename union unsigned using virtual void volatile wchar_t while xor xor_eq
        """.split()
    ),
}

_LANGUAGE_ALIASES = {
    "js": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "c++": "cpp",
    "c": "cpp",
}

_MULTI_OPERATORS = tuple(
    sorted(
        {
            ">>>=",
            "**=",
            "===",
            "!==",
            ">>>",
            "<<=",
            ">>=",
            "->*",
            "...",
            "&&=",
            "||=",
            "??=",
            "?.",
            "=>",
            "==",
            "!=",
            "<=",
            ">=",
            "++",
            "--",
            "&&",
            "||",
            "<<",
            ">>",
            "+=",
            "-=",
            "*=",
            "/=",
            "%=",
            "&=",
            "|=",
            "^=",
            "**",
            "//",
            "->",
            "::",
            ".*",
            "??",
            ":=",
            "<=>",
            "<:",
            ":>",
            "<%",
            "%>",
            "%:",
            "##",
        },
        key=lambda value: (-len(value), value),
    )
)

_IDENTIFIER_START = re.compile(r"[^\W\d]\w*", re.UNICODE)
_NUMBER = re.compile(
    r"""
    (?:
        0[xX][0-9a-fA-F](?:_?[0-9a-fA-F])*
        | 0[bB][01](?:_?[01])*
        | 0[oO][0-7](?:_?[0-7])*
        | (?:\d(?:_?\d)*)?\.\d(?:_?\d)*(?:[eE][+-]?\d(?:_?\d)*)?
        | \d(?:_?\d)*(?:\.\d(?:_?\d)*)?(?:[eE][+-]?\d(?:_?\d)*)?
    )
    """,
    re.VERBOSE,
)


class Lexer:
    """Lossless lexer for supported programming languages."""

    supported_languages = (
        "cpp",
        "java",
        "javascript",
        "python",
        "typescript",
    )

    def normalize_language(self, language: str) -> str:
        """Normalize a language name and reject unsupported values."""
        normalized = _LANGUAGE_ALIASES.get(language.lower(), language.lower())

        if normalized not in _KEYWORDS:
            raise ValueError(f"Unsupported language: {language}")

        return normalized

    @staticmethod
    def _identifier_start(source: str, position: int) -> bool:
        return _IDENTIFIER_START.match(source, position) is not None

    @staticmethod
    def _identifier_end(source: str, position: int) -> int:
        match = _IDENTIFIER_START.match(source, position)
        return match.end() if match else position

    @staticmethod
    def _string_prefix(source: str, position: int, language: str) -> int:
        """Return the quote position for a string, including Python prefixes."""
        if language != "python":
            return position if source[position] in "\"'`" else -1

        match = re.match(
            r"(?i:(?:fr|rf|br|rb|f|r|u|b))?(?=[\"'])",
            source[position:],
        )

        if match is None:
            return -1

        quote_position = position + match.end()

        if quote_position < len(source) and source[quote_position] in "\"'":
            return quote_position

        return -1

    @staticmethod
    def _consume_string(source: str, quote_position: int) -> int:
        quote = source[quote_position]
        triple = source.startswith(quote * 3, quote_position)
        delimiter = quote * 3 if triple else quote
        position = quote_position + len(delimiter)

        while position < len(source):
            if source[position] == "\\":
                position = min(position + 2, len(source))
                continue

            if source.startswith(delimiter, position):
                return position + len(delimiter)

            if not triple and source[position] in "\r\n":
                return position

            position += 1

        return len(source)

    @staticmethod
    def _consume_line_comment(source: str, position: int) -> int:
        newline = source.find("\n", position)
        return len(source) if newline == -1 else newline

    @staticmethod
    def _consume_block_comment(source: str, position: int) -> int:
        closing = source.find("*/", position + 2)
        return len(source) if closing == -1 else closing + 2

    def tokenize_code(self, source: str, language: str) -> tuple[Lexeme, ...]:
        """Tokenize source code without losing or changing source characters."""
        if not isinstance(source, str):
            raise TypeError("source must be a string")

        language = self.normalize_language(language)
        lexemes: list[Lexeme] = []
        position = 0
        length = len(source)

        while position < length:
            start = position
            character = source[position]

            if character.isspace():
                position += 1
                while position < length and source[position].isspace():
                    position += 1
                kind = "whitespace"

            elif character == "#" and language == "python":
                position = self._consume_line_comment(source, position)
                kind = "comment"

            elif source.startswith("//", position) and language != "python":
                position = self._consume_line_comment(source, position)
                kind = "comment"

            elif source.startswith("/*", position) and language != "python":
                position = self._consume_block_comment(source, position)
                kind = "comment"

            else:
                quote_position = self._string_prefix(source, position, language)

                if quote_position >= 0:
                    position = self._consume_string(source, quote_position)
                    kind = "string"

                elif self._identifier_start(source, position):
                    position = self._identifier_end(source, position)
                    value = source[start:position]
                    kind = "keyword" if value in _KEYWORDS[language] else "identifier"

                else:
                    number_match = _NUMBER.match(source, position)

                    if number_match is not None:
                        position = number_match.end()
                        kind = "number"

                    else:
                        operator = next(
                            (
                                item
                                for item in _MULTI_OPERATORS
                                if source.startswith(item, position)
                            ),
                            None,
                        )

                        if operator is not None:
                            position += len(operator)
                            kind = "operator"

                        elif character in "+-*/%=<>!&|^~?:.":
                            position += 1
                            kind = "operator"

                        elif character in "()[]{};,@":
                            position += 1
                            kind = "punctuation"

                        else:
                            position += 1
                            kind = "unknown"

            lexemes.append(Lexeme(kind=kind, text=source[start:position]))

        return tuple(lexemes)

    def tokenize_text(self, text: str) -> tuple[Lexeme, ...]:
        """Tokenize natural-language text while preserving every character."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        lexemes: list[Lexeme] = []
        position = 0

        while position < len(text):
            start = position
            character = text[position]

            if character.isspace():
                position += 1
                while position < len(text) and text[position].isspace():
                    position += 1
                kind = "whitespace"

            elif character.isalnum() or character == "_":
                position += 1
                while position < len(text) and (
                    text[position].isalnum() or text[position] == "_"
                ):
                    position += 1
                kind = "word"

            else:
                position += 1
                kind = "punctuation"

            lexemes.append(Lexeme(kind=kind, text=text[start:position]))

        return tuple(lexemes)
