package jobs

import (
	"context"
	"fmt"
	"strconv"
	"time"

	batchv1 "k8s.io/api/batch/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes"

	"github.com/jgornet/singlomers-serve/server/internal/store"
)

const (
	LabelApp     = "app.kubernetes.io/component"
	LabelJobID   = "singlomers.com/cpu-job-id"
	LabelAttempt = "singlomers.com/cpu-job-attempt"
)

var permanentWaitingReasons = map[string]bool{
	"ImagePullBackOff":           true,
	"ErrImagePull":               true,
	"CreateContainerConfigError": true,
	"InvalidImageName":           true,
}

type KubeConfig struct {
	Namespace      string
	WorkerImage    string
	WorkerSA       string
	NodePoolLabel  string
	NodePoolValue  string
	SchedulingWait time.Duration
}

type KubeJobDispatcher struct {
	client kubernetes.Interface
	cfg    KubeConfig
}

func NewKubeJobDispatcher(client kubernetes.Interface, cfg KubeConfig) *KubeJobDispatcher {
	if cfg.WorkerSA == "" {
		cfg.WorkerSA = "singlomers-worker"
	}
	if cfg.SchedulingWait <= 0 {
		cfg.SchedulingWait = 10 * time.Minute
	}
	return &KubeJobDispatcher{client: client, cfg: cfg}
}

func ClassifyPendingPod(pod *corev1.Pod, launchedAt, now time.Time, schedulingWait time.Duration) (PendingAction, string) {
	if schedulingWait <= 0 {
		schedulingWait = 10 * time.Minute
	}
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.State.Waiting != nil && permanentWaitingReasons[cs.State.Waiting.Reason] {
			return PendingFailPermanent, cs.State.Waiting.Reason + ": " + cs.State.Waiting.Message
		}
	}
	if now.Sub(launchedAt) < schedulingWait {
		return PendingWait, ""
	}
	for _, cond := range pod.Status.Conditions {
		if cond.Type == corev1.PodScheduled && cond.Status == corev1.ConditionFalse &&
			cond.Reason == corev1.PodReasonUnschedulable {
			return PendingStockoutRequeue, cond.Message
		}
	}
	return PendingFailPermanent, "pod pending over scheduling timeout without Unschedulable condition"
}

func (k *KubeJobDispatcher) Launch(ctx context.Context, job store.CPUJob, specURL, signURL, signToken string) (string, error) {
	pol := PolicyFor(job.Kind)
	backoff := int32(0)
	ttl := int32(300)
	autoMount := false

	labels := map[string]string{
		LabelApp:     "singlomers-worker",
		LabelJobID:   job.ID.String(),
		LabelAttempt: strconv.Itoa(job.Attempt),
	}

	var nodeSelector map[string]string
	if k.cfg.NodePoolLabel != "" && k.cfg.NodePoolValue != "" {
		nodeSelector = map[string]string{k.cfg.NodePoolLabel: k.cfg.NodePoolValue}
	}

	k8sJob := &batchv1.Job{
		ObjectMeta: metav1.ObjectMeta{
			Name:      job.K8sJobName,
			Namespace: k.cfg.Namespace,
			Labels:    labels,
		},
		Spec: batchv1.JobSpec{
			BackoffLimit:            &backoff,
			TTLSecondsAfterFinished: &ttl,
			// ActiveDeadlineSeconds intentionally omitted: deadlines measure strictly from container_started_at.
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{
					ServiceAccountName:           k.cfg.WorkerSA,
					AutomountServiceAccountToken: &autoMount,
					RestartPolicy:                corev1.RestartPolicyNever,
					NodeSelector:                 nodeSelector,
					Containers: []corev1.Container{
						{
							Name:  "worker",
							Image: k.cfg.WorkerImage,
							Args:  []string{"run", "--spec-url", specURL, "--sign-url", signURL, "--job-id", job.ID.String()},
							Env: []corev1.EnvVar{
								{Name: "JOB_SIGN_TOKEN", Value: signToken},
							},
							Resources: corev1.ResourceRequirements{
								Requests: corev1.ResourceList{
									corev1.ResourceCPU:    resource.MustParse(pol.CPURequest),
									corev1.ResourceMemory: resource.MustParse(pol.MemRequest),
								},
								Limits: corev1.ResourceList{
									corev1.ResourceCPU:    resource.MustParse(pol.CPULimit),
									corev1.ResourceMemory: resource.MustParse(pol.MemLimit),
								},
							},
							VolumeMounts: []corev1.VolumeMount{
								{Name: "scratch", MountPath: "/tmp"},
							},
						},
					},
					Volumes: []corev1.Volume{
						{Name: "scratch", VolumeSource: corev1.VolumeSource{EmptyDir: &corev1.EmptyDirVolumeSource{}}},
					},
				},
			},
		},
	}

	_, err := k.client.BatchV1().Jobs(k.cfg.Namespace).Create(ctx, k8sJob, metav1.CreateOptions{})
	if err != nil && !apierrors.IsAlreadyExists(err) {
		return "", err
	}
	return job.K8sJobName, nil
}

func (k *KubeJobDispatcher) Cancel(ctx context.Context, k8sName string) error {
	if k8sName == "" {
		return nil
	}
	prop := metav1.DeletePropagationBackground
	err := k.client.BatchV1().Jobs(k.cfg.Namespace).Delete(ctx, k8sName, metav1.DeleteOptions{
		PropagationPolicy: &prop,
	})
	if apierrors.IsNotFound(err) {
		return nil
	}
	return err
}

func (k *KubeJobDispatcher) Inspect(ctx context.Context, k8sName string, launchedAt, now time.Time) (JobInspect, error) {
	j, err := k.client.BatchV1().Jobs(k.cfg.Namespace).Get(ctx, k8sName, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return JobInspect{Exists: false}, nil
	}
	if err != nil {
		return JobInspect{}, err
	}
	out := JobInspect{Exists: true}
	if j.Status.Succeeded > 0 {
		out.Succeeded = true
		return out, nil
	}
	if j.Status.Failed > 0 {
		out.Failed = true
		out.FailReason = "kubernetes job pod failed"
		return out, nil
	}
	pods, err := k.client.CoreV1().Pods(k.cfg.Namespace).List(ctx, metav1.ListOptions{
		LabelSelector: fmt.Sprintf("job-name=%s", k8sName),
	})
	if err != nil {
		return out, err
	}
	for i := range pods.Items {
		pod := &pods.Items[i]
		for _, cs := range pod.Status.ContainerStatuses {
			if cs.State.Running != nil {
				st := cs.State.Running.StartedAt.Time
				if st.IsZero() {
					st = now
				}
				out.ContainerStarted = &st
				return out, nil
			}
			if cs.State.Terminated != nil {
				if cs.State.Terminated.ExitCode == 0 {
					out.Succeeded = true
				} else {
					out.Failed = true
					out.FailReason = fmt.Sprintf("%s (exit %d)", cs.State.Terminated.Reason, cs.State.Terminated.ExitCode)
				}
				return out, nil
			}
		}
		action, reason := ClassifyPendingPod(pod, launchedAt, now, k.cfg.SchedulingWait)
		out.PendingAction = action
		out.PendingReason = reason
	}
	return out, nil
}

func (k *KubeJobDispatcher) Watch(ctx context.Context, onEvent func(JobEvent)) error {
	<-ctx.Done()
	return ctx.Err()
}
