pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

// The device half of CAP-1, in the language CAP-5 was written for.
//
// CAP-5 chose HTTP/REST over a custom TCP framing precisely so that the
// device could be written in anything: "最通用 + 用户自部署最方便 + 可能换语言".
// core/device.py is this same thing in Python, for a machine with a camera
// and a microphone; this is it for a phone, because the author's computer
// cannot stay on all day and the phone is what is actually with him.
//
// What it must NOT do is the more important half (CAP-7): no perception, no
// judgement about what is worth sending, and no reading of what the host
// decided about it.  It captures raw bytes and ships them.  That is all -
// which is why app/build.gradle.kts declares no dependencies at all.
rootProject.name = "a-nice-bot-device"
include(":app")
