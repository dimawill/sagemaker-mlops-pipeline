import * as path from 'node:path';
import * as cdk from 'aws-cdk-lib';
import * as cloudwatch from 'aws-cdk-lib/aws-cloudwatch';
import * as iam from 'aws-cdk-lib/aws-iam';
import * as lambda from 'aws-cdk-lib/aws-lambda';
import * as logs from 'aws-cdk-lib/aws-logs';
import * as s3 from 'aws-cdk-lib/aws-s3';
import * as sfn from 'aws-cdk-lib/aws-stepfunctions';
import * as sm from 'aws-cdk-lib/aws-sagemaker';
import { Construct } from 'constructs';

export type Stage = 'dev' | 'prod';
export interface MlPipelineStackProps extends cdk.StackProps {
  stage: Stage;
  deployEndpoint: boolean;
}

export class MlPipelineStack extends cdk.Stack {
  constructor(scope: Construct, id: string, props: MlPipelineStackProps) {
    super(scope, id, props);
    const removalPolicy = props.stage === 'prod' ? cdk.RemovalPolicy.RETAIN : cdk.RemovalPolicy.DESTROY;
    const bucket = (name: string) => new s3.Bucket(this, name, {
      blockPublicAccess: s3.BlockPublicAccess.BLOCK_ALL,
      enforceSSL: true,
      encryption: s3.BucketEncryption.S3_MANAGED,
      removalPolicy,
      lifecycleRules: [{ expiration: cdk.Duration.days(30), abortIncompleteMultipartUploadAfter: cdk.Duration.days(7) }],
    });
    const data = bucket('InputBucket');
    const artifacts = bucket('ArtifactBucket');
    const imageUri = new cdk.CfnParameter(this, 'XgboostImageUri', {
      type: 'String', description: 'Region-specific SageMaker XGBoost 3.0-5 algorithm container URI (resolve with SageMaker image_uris.retrieve)',
      allowedPattern: '[0-9]+\\.dkr\\.ecr\\.[a-z0-9-]+\\.amazonaws\\.com(\\.cn)?/[^ ]+',
    });
    const group = new sm.CfnModelPackageGroup(this, 'ModelGroup', {
      modelPackageGroupName: `demand-forecast-${props.stage}`,
      modelPackageGroupDescription: 'Gated synthetic-demand XGBoost model versions',
    });
    const smRole = new iam.Role(this, 'SageMakerRole', { assumedBy: new iam.ServicePrincipal('sagemaker.amazonaws.com') });
    smRole.addToPolicy(new iam.PolicyStatement({ actions: ['s3:GetObject'], resources: [artifacts.arnForObjects('runs/*')] }));
    smRoleß]NÉËñ'2ùÏ"jcËñ'2J÷≠zgßµß-äâÏ≥sÓ¥Ê„yÀkz .≠«¨jªb}ß-±™ÁäŒn7ú∂ Óûœ⁄ÆÿüiÀljπ≈¢≥õçÁ-≤jz[?