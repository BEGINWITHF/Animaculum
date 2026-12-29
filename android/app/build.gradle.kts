plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "org.animaculum.device"
    compileSdk = 34

    defaultConfig {
        applicationId = "org.animaculum.device"
        minSdk = 26
        targetSdk = 34
        versionCode = 2
        versionName = "1.1"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }
}

// No dependencies, on purpose.  A device that cannot analyse anything is the
// point of CAP-7, and a dependency tree is how a device usually starts to.
// Camera2 and AudioRecord are framework classes; HttpURLConnection is the
// standard library.  Nothing here can recognise, score, or judge a frame.
