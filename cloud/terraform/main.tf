# Datum cloud infrastructure.
#
# Three concerns, deliberately small:
#   1. HD map storage: tile JSON in S3, tile index in DynamoDB.
#   2. Model artifacts: trained ONNX maskers, versioned in S3.
#   3. Training: an IAM role SageMaker assumes to run train.py.
#
# The vehicle only ever reads. Nothing in the control loop calls AWS;
# the tile client prefetches a 3x3 block ahead of the vehicle so a
# network drop degrades to "no new tiles" rather than "no pose".

terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

provider "aws" {
  region = var.region
}

variable "region" {
  default = "us-east-1"
}

variable "project" {
  default = "datum"
}

# ---- Map storage ------------------------------------------------------

resource "aws_s3_bucket" "map_tiles" {
  bucket = "${var.project}-map-tiles"
}

resource "aws_s3_bucket_versioning" "map_tiles" {
  bucket = aws_s3_bucket.map_tiles.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_dynamodb_table" "tile_index" {
  name         = "${var.project}-tile-index"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "tile_key"

  attribute {
    name = "tile_key"
    type = "S"
  }
}

# ---- Model artifacts --------------------------------------------------

resource "aws_s3_bucket" "models" {
  bucket = "${var.project}-models"
}

resource "aws_s3_bucket_versioning" "models" {
  bucket = aws_s3_bucket.models.id
  versioning_configuration { status = "Enabled" }
}

# ---- SageMaker training role -----------------------------------------

resource "aws_iam_role" "sagemaker_training" {
  name = "${var.project}-sagemaker-training"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "sagemaker.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "training_s3" {
  name = "training-s3-access"
  role = aws_iam_role.sagemaker_training.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
      Resource = [
        aws_s3_bucket.models.arn,
        "${aws_s3_bucket.models.arn}/*",
      ]
    }]
  })
}

# ---- Vehicle read-only role ------------------------------------------

resource "aws_iam_role" "vehicle" {
  name = "${var.project}-vehicle"
  # In production this trust policy targets AWS IoT credential provider
  # so on-board compute exchanges an X.509 cert for temporary creds.
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "credentials.iot.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy" "vehicle_read" {
  name = "vehicle-map-read"
  role = aws_iam_role.vehicle.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = ["${aws_s3_bucket.map_tiles.arn}/*", "${aws_s3_bucket.models.arn}/*"]
      },
      {
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem"]
        Resource = [aws_dynamodb_table.tile_index.arn]
      },
    ]
  })
}

output "map_bucket" {
  value = aws_s3_bucket.map_tiles.bucket
}

output "tile_table" {
  value = aws_dynamodb_table.tile_index.name
}
