package com.enchancer.audio

/**
 * A minimal JSON reader for the test reference file.
 *
 * `org.json` is part of Android but its implementation in a plain JVM unit test
 * is a stub that throws, and adding a JSON library just for tests pulls a
 * dependency into the project for one file of six keys. This reader handles the
 * subset `reference.json` actually contains - objects, arrays, numbers, strings
 * and the literals - and fails loudly on anything else, which is the right
 * behaviour for a file the build generates.
 */
object Json {

    sealed class Value {
        data class Obj(val entries: Map<String, Value>) : Value() {
            operator fun get(key: String): Value =
                entries[key] ?: error("missing key '$key'")
            fun double(key: String): Double = (this[key] as Num).value
            fun int(key: String): Int = (this[key] as Num).value.toInt()
            fun string(key: String): String = (this[key] as Str).value
            fun obj(key: String): Obj = this[key] as Obj
            fun array(key: String): Arr = this[key] as Arr
        }
        data class Arr(val items: List<Value>) : Value() {
            val size: Int get() = items.size
            operator fun get(index: Int): Value = items[index]
            fun obj(index: Int): Obj = items[index] as Obj
            fun double(index: Int): Double = (items[index] as Num).value
        }
        data class Num(val value: Double) : Value()
        data class Str(val value: String) : Value()
        data class Bool(val value: Boolean) : Value()
        object Null : Value()
    }

    fun parse(text: String): Value = Reader(text).run {
        val value = readValue()
        skipWhitespace()
        require(position >= text.length) { "trailing content at $position" }
        value
    }

    private class Reader(private val text: String) {
        var position = 0

        fun skipWhitespace() {
            while (position < text.length && text[position].isWhitespace()) position++
        }

        fun readValue(): Value {
            skipWhitespace()
            require(position < text.length) { "unexpected end of input" }
            return when (val char = text[position]) {
                '{' -> readObject()
                '[' -> readArray()
                '"' -> Value.Str(readString())
                't' -> { expect("true"); Value.Bool(true) }
                'f' -> { expect("false"); Value.Bool(false) }
                'n' -> { expect("null"); Value.Null }
                else -> {
                    require(char == '-' || char.isDigit()) {
                        "unexpected character '$char' at $position"
                    }
                    readNumber()
                }
            }
        }

        private fun expect(literal: String) {
            require(text.startsWith(literal, position)) { "expected $literal at $position" }
            position += literal.length
        }

        private fun readObject(): Value.Obj {
            position++ // {
            val entries = LinkedHashMap<String, Value>()
            skipWhitespace()
            if (position < text.length && text[position] == '}') {
                position++
                return Value.Obj(entries)
            }
            while (true) {
                skipWhitespace()
                val key = readString()
                skipWhitespace()
                require(position < text.length && text[position] == ':') {
                    "expected ':' at $position"
                }
                position++
                entries[key] = readValue()
                skipWhitespace()
                require(position < text.length) { "unterminated object" }
                when (text[position]) {
                    ',' -> position++
                    '}' -> { position++; return Value.Obj(entries) }
                    else -> error("expected ',' or '}' at $position")
                }
            }
        }

        private fun readArray(): Value.Arr {
            position++ // [
            val items = ArrayList<Value>()
            skipWhitespace()
            if (position < text.length && text[position] == ']') {
                position++
                return Value.Arr(items)
            }
            while (true) {
                items.add(readValue())
                skipWhitespace()
                require(position < text.length) { "unterminated array" }
                when (text[position]) {
                    ',' -> position++
                    ']' -> { position++; return Value.Arr(items) }
                    else -> error("expected ',' or ']' at $position")
                }
            }
        }

        private fun readString(): String {
            require(position < text.length && text[position] == '"') {
                "expected a string at $position"
            }
            position++
            val builder = StringBuilder()
            while (position < text.length) {
                when (val char = text[position++]) {
                    '"' -> return builder.toString()
                    '\\' -> {
                        require(position < text.length) { "trailing escape" }
                        when (val escape = text[position++]) {
                            '"' -> builder.append('"')
                            '\\' -> builder.append('\\')
                            '/' -> builder.append('/')
                            'b' -> builder.append('\b')
                            'f' -> builder.append('\u000C')
                            'n' -> builder.append('\n')
                            'r' -> builder.append('\r')
                            't' -> builder.append('\t')
                            'u' -> {
                                val hex = text.substring(position, position + 4)
                                builder.append(hex.toInt(16).toChar())
                                position += 4
                            }
                            else -> error("unknown escape '\\$escape'")
                        }
                    }
                    else -> builder.append(char)
                }
            }
            error("unterminated string")
        }

        private fun readNumber(): Value.Num {
            val start = position
            if (position < text.length && text[position] == '-') position++
            while (position < text.length &&
                   (text[position].isDigit() || text[position] in ".eE+-")) {
                position++
            }
            return Value.Num(text.substring(start, position).toDouble())
        }
    }
}
