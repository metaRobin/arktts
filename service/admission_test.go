package service

import (
	"testing"

	"github.com/metaRobin/arktts/runtime"
)

// TestAdmissionBoundedQueue 验证入队名额有界：占满后拒绝，释放后可再获取。
func TestAdmissionBoundedQueue(t *testing.T) {
	s := &Server{admission: make(chan struct{}, 2)}

	for i := 0; i < 2; i++ {
		if !s.tryAcquireAdmission() {
			t.Fatalf("第 %d 次获取应成功", i+1)
		}
	}
	if s.tryAcquireAdmission() {
		t.Fatal("队列已满时应拒绝")
	}

	s.releaseAdmission()
	if !s.tryAcquireAdmission() {
		t.Fatal("释放一个名额后应可再次获取")
	}
	if s.tryAcquireAdmission() {
		t.Fatal("再次占满后应拒绝")
	}
}

// TestAdmissionDefaultCapacity 验证 New 初始化的默认容量为 maxPendingRequests。
// 使用未初始化 engine 的 Runtime 零值（Engine() 返回 nil），不触碰模型与 ONNX 资源。
func TestAdmissionDefaultCapacity(t *testing.T) {
	s := New(&runtime.Runtime{}, 5, "")

	if cap(s.admission) != maxPendingRequests {
		t.Fatalf("admission 容量 = %d, want %d", cap(s.admission), maxPendingRequests)
	}
	for i := 0; i < maxPendingRequests; i++ {
		if !s.tryAcquireAdmission() {
			t.Fatalf("第 %d 次获取应成功", i+1)
		}
	}
	if s.tryAcquireAdmission() {
		t.Fatal("达到上限后应拒绝")
	}
	for i := 0; i < maxPendingRequests; i++ {
		s.releaseAdmission()
	}
}
