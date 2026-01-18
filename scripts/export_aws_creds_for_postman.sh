#!/bin/bash
# Export AWS credentials for use in Postman
# Usage: ./scripts/export_aws_creds_for_postman.sh [profile]

PROFILE=${1:-saml}

echo "Exporting AWS credentials for profile: $PROFILE"
echo "================================================"
echo ""

# Get credentials
CREDS=$(AWS_PROFILE=$PROFILE aws configure export-credentials --format json 2>/dev/null)

if [ $? -ne 0 ]; then
    echo "Error: Failed to get credentials. Make sure you're authenticated."
    echo "For SAML, run your SSO login command first."
    exit 1
fi

ACCESS_KEY=$(echo $CREDS | python3 -c "import sys,json; print(json.load(sys.stdin)['AccessKeyId'])")
SECRET_KEY=$(echo $CREDS | python3 -c "import sys,json; print(json.load(sys.stdin)['SecretAccessKey'])")
SESSION_TOKEN=$(echo $CREDS | python3 -c "import sys,json; print(json.load(sys.stdin).get('SessionToken',''))")

echo "Copy these values to your Postman environment:"
echo ""
echo "aws_access_key:"
echo "$ACCESS_KEY"
echo ""
echo "aws_secret_key:"
echo "$SECRET_KEY"
echo ""
if [ -n "$SESSION_TOKEN" ]; then
    echo "aws_session_token:"
    echo "$SESSION_TOKEN"
    echo ""
fi

echo "================================================"
echo "Note: These credentials may expire. Re-run this script if you get 403 errors."
