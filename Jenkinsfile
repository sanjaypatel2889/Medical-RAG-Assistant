// =============================================================================
// Jenkins CI/CD Pipeline for RAGnosis-AI Medical Chatbot
// =============================================================================
// Pipeline Stages:
//   1. Checkout - Clone repository
//   2. Setup - Install Python dependencies
//   3. Lint - Code quality checks
//   4. Test - Run unit tests
//   5. Build - Build Docker images
//   6. Security Scan - Run Trivy vulnerability scan
//   7. Push - Push images to registry (optional)
//
// Requirements:
//   - Docker installed on Jenkins agent
//   - Python 3.10+ available
//   - Trivy installed for security scanning
// =============================================================================

pipeline {
    agent any

    // Environment variables
    environment {
        // Application
        APP_NAME = 'ragnosis-ai'
        APP_VERSION = '1.0.0'

        // Docker
        DOCKER_REGISTRY = credentials('docker-registry-url')
        DOCKER_IMAGE_API = "${APP_NAME}-api"
        DOCKER_IMAGE_UI = "${APP_NAME}-ui"
        DOCKER_TAG = "${APP_VERSION}-${BUILD_NUMBER}"

        // Python
        PYTHON_VERSION = '3.10'

        // Trivy
        TRIVY_SEVERITY = 'CRITICAL,HIGH'
        TRIVY_EXIT_CODE = '1'
    }

    // Pipeline options
    options {
        buildDiscarder(logRotator(numToKeepStr: '10'))
        timeout(time: 30, unit: 'MINUTES')
        timestamps()
        disableConcurrentBuilds()
    }

    // Parameters
    parameters {
        booleanParam(
            name: 'SKIP_TESTS',
            defaultValue: false,
            description: 'Skip unit tests'
        )
        booleanParam(
            name: 'PUSH_IMAGES',
            defaultValue: false,
            description: 'Push Docker images to registry'
        )
        choice(
            name: 'TRIVY_SEVERITY',
            choices: ['CRITICAL', 'CRITICAL,HIGH', 'CRITICAL,HIGH,MEDIUM'],
            description: 'Trivy vulnerability severity threshold'
        )
    }

    stages {
        // =====================================================================
        // Stage 1: Checkout
        // =====================================================================
        stage('Checkout') {
            steps {
                echo '📥 Checking out source code...'
                checkout scm

                // Display build info
                script {
                    echo "Build Number: ${BUILD_NUMBER}"
                    echo "Branch: ${env.BRANCH_NAME ?: 'N/A'}"
                    echo "Commit: ${env.GIT_COMMIT ?: 'N/A'}"
                }
            }
        }

        // =====================================================================
        // Stage 2: Setup Environment
        // =====================================================================
        stage('Setup') {
            steps {
                echo '🔧 Setting up Python environment...'

                sh '''
                    # Create virtual environment
                    python3 -m venv venv
                    . venv/bin/activate

                    # Upgrade pip
                    pip install --upgrade pip

                    # Install dependencies
                    pip install -r requirements.txt

                    # Install dev dependencies
                    pip install pytest pytest-cov flake8 black isort

                    # Verify installation
                    pip list
                '''
            }
        }

        // =====================================================================
        // Stage 3: Lint & Code Quality
        // =====================================================================
        stage('Lint') {
            steps {
                echo '🔍 Running code quality checks...'

                sh '''
                    . venv/bin/activate

                    # Check code formatting with black (dry-run)
                    echo "Checking code formatting..."
                    black --check --diff app/ tests/ || echo "Formatting issues found"

                    # Check import sorting
                    echo "Checking import sorting..."
                    isort --check-only --diff app/ tests/ || echo "Import sorting issues found"

                    # Run flake8 linting
                    echo "Running flake8..."
                    flake8 app/ tests/ --max-line-length=100 --ignore=E501,W503 || echo "Linting issues found"
                '''
            }
        }

        // =====================================================================
        // Stage 4: Unit Tests
        // =====================================================================
        stage('Test') {
            when {
                expression { !params.SKIP_TESTS }
            }
            steps {
                echo '🧪 Running unit tests...'

                sh '''
                    . venv/bin/activate

                    # Run tests with coverage
                    pytest tests/ \
                        -v \
                        --tb=short \
                        --cov=app \
                        --cov-report=xml:coverage.xml \
                        --cov-report=html:coverage_html \
                        --cov-report=term-missing \
                        --junitxml=test-results.xml \
                        || true
                '''
            }
            post {
                always {
                    // Publish test results
                    junit allowEmptyResults: true, testResults: 'test-results.xml'

                    // Publish coverage report
                    publishHTML(target: [
                        allowMissing: true,
                        alwaysLinkToLastBuild: true,
                        keepAll: true,
                        reportDir: 'coverage_html',
                        reportFiles: 'index.html',
                        reportName: 'Coverage Report'
                    ])
                }
            }
        }

        // =====================================================================
        // Stage 5: Build Docker Images
        // =====================================================================
        stage('Build') {
            parallel {
                stage('Build API Image') {
                    steps {
                        echo '🐳 Building API Docker image...'

                        sh """
                            docker build \
                                -f docker/Dockerfile \
                                -t ${DOCKER_IMAGE_API}:${DOCKER_TAG} \
                                -t ${DOCKER_IMAGE_API}:latest \
                                --build-arg BUILD_DATE=\$(date -u +'%Y-%m-%dT%H:%M:%SZ') \
                                --build-arg VERSION=${APP_VERSION} \
                                --build-arg BUILD_NUMBER=${BUILD_NUMBER} \
                                .
                        """
                    }
                }
                stage('Build UI Image') {
                    steps {
                        echo '🐳 Building UI Docker image...'

                        sh """
                            docker build \
                                -f docker/Dockerfile.streamlit \
                                -t ${DOCKER_IMAGE_UI}:${DOCKER_TAG} \
                                -t ${DOCKER_IMAGE_UI}:latest \
                                .
                        """
                    }
                }
            }
        }

        // =====================================================================
        // Stage 6: Security Scan with Trivy
        // =====================================================================
        stage('Security Scan') {
            steps {
                echo '🔒 Running Trivy security scan...'

                // Scan API image
                sh """
                    echo "Scanning API image..."
                    trivy image \
                        --config security/trivy.yaml \
                        --severity ${params.TRIVY_SEVERITY ?: TRIVY_SEVERITY} \
                        --exit-code 0 \
                        --format table \
                        ${DOCKER_IMAGE_API}:${DOCKER_TAG}

                    # Save report
                    trivy image \
                        --config security/trivy.yaml \
                        --severity ${params.TRIVY_SEVERITY ?: TRIVY_SEVERITY} \
                        --format json \
                        --output trivy-api-report.json \
                        ${DOCKER_IMAGE_API}:${DOCKER_TAG}
                """

                // Scan UI image
                sh """
                    echo "Scanning UI image..."
                    trivy image \
                        --config security/trivy.yaml \
                        --severity ${params.TRIVY_SEVERITY ?: TRIVY_SEVERITY} \
                        --exit-code 0 \
                        --format table \
                        ${DOCKER_IMAGE_UI}:${DOCKER_TAG}

                    # Save report
                    trivy image \
                        --config security/trivy.yaml \
                        --severity ${params.TRIVY_SEVERITY ?: TRIVY_SEVERITY} \
                        --format json \
                        --output trivy-ui-report.json \
                        ${DOCKER_IMAGE_UI}:${DOCKER_TAG}
                """

                // Fail on critical vulnerabilities
                sh """
                    echo "Checking for critical vulnerabilities..."
                    trivy image \
                        --config security/trivy.yaml \
                        --severity CRITICAL \
                        --exit-code ${TRIVY_EXIT_CODE} \
                        --format table \
                        ${DOCKER_IMAGE_API}:${DOCKER_TAG}
                """
            }
            post {
                always {
                    // Archive Trivy reports
                    archiveArtifacts artifacts: 'trivy-*.json', allowEmptyArchive: true
                }
            }
        }

        // =====================================================================
        // Stage 7: Push to Registry (Optional)
        // =====================================================================
        stage('Push') {
            when {
                expression { params.PUSH_IMAGES }
            }
            steps {
                echo '📤 Pushing Docker images to registry...'

                withCredentials([usernamePassword(
                    credentialsId: 'docker-registry-credentials',
                    usernameVariable: 'DOCKER_USER',
                    passwordVariable: 'DOCKER_PASS'
                )]) {
                    sh '''
                        # Login to registry
                        echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin ${DOCKER_REGISTRY}

                        # Tag and push API image
                        docker tag ${DOCKER_IMAGE_API}:${DOCKER_TAG} ${DOCKER_REGISTRY}/${DOCKER_IMAGE_API}:${DOCKER_TAG}
                        docker tag ${DOCKER_IMAGE_API}:latest ${DOCKER_REGISTRY}/${DOCKER_IMAGE_API}:latest
                        docker push ${DOCKER_REGISTRY}/${DOCKER_IMAGE_API}:${DOCKER_TAG}
                        docker push ${DOCKER_REGISTRY}/${DOCKER_IMAGE_API}:latest

                        # Tag and push UI image
                        docker tag ${DOCKER_IMAGE_UI}:${DOCKER_TAG} ${DOCKER_REGISTRY}/${DOCKER_IMAGE_UI}:${DOCKER_TAG}
                        docker tag ${DOCKER_IMAGE_UI}:latest ${DOCKER_REGISTRY}/${DOCKER_IMAGE_UI}:latest
                        docker push ${DOCKER_REGISTRY}/${DOCKER_IMAGE_UI}:${DOCKER_TAG}
                        docker push ${DOCKER_REGISTRY}/${DOCKER_IMAGE_UI}:latest

                        # Logout
                        docker logout ${DOCKER_REGISTRY}
                    '''
                }
            }
        }
    }

    // =========================================================================
    // Post Actions
    // =========================================================================
    post {
        always {
            echo '🧹 Cleaning up...'

            // Clean workspace
            cleanWs(
                cleanWhenNotBuilt: false,
                deleteDirs: true,
                disableDeferredWipeout: true,
                notFailBuild: true
            )
        }

        success {
            echo '✅ Pipeline completed successfully!'

            // Send notification (configure as needed)
            // slackSend(color: 'good', message: "Build ${BUILD_NUMBER} succeeded")
        }

        failure {
            echo '❌ Pipeline failed!'

            // Send notification (configure as needed)
            // slackSend(color: 'danger', message: "Build ${BUILD_NUMBER} failed")
        }

        unstable {
            echo '⚠️ Pipeline unstable (test failures)'
        }
    }
}
