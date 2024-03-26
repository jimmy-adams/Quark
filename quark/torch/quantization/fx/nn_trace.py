#
# Copyright 2019 Xilinx Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import torch
import torch._C as _C
from torch.fx import Tracer
from typing import Callable, Tuple, Any, Dict
from torch.fx._symbolic_trace import _Patcher
from torch.fx.proxy import Scope, ScopeContextManager
from torch.fx.graph import Graph
import torch.utils._pytree as pytree

_orig_module_call: Callable = torch.nn.Module.__call__


class TracerTensor(torch.Tensor):

    @staticmethod
    def __new__(cls, elem, proxy):
        return super().__new__(cls, elem)

    def __init__(self, elem, proxy):
        self.proxy = proxy


    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):

        def _to_tensor(ret):
            if isinstance(ret, TracerTensor):
                return ret.as_subclass(torch.Tensor)

            elif isinstance(ret, (tuple, list)):
                # Also handles things like namedtuples
                return type(ret)(_to_tensor(r) for r in ret)
            else:
                return ret

        ret = super().__torch_function__(func, types, args, kwargs)
        with _C.DisableTorchFunctionSubclass():
            return _to_tensor(ret)


class NNModuleTracer(Tracer):

    def __init__(self) -> None:
        super().__init__()

    def call_module(
        self,
        m: torch.nn.Module,
        forward: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:

        def wrap(t, p):
            return TracerTensor(t, p)

        module_qualified_name = self.path_of_module(m)
        with ScopeContextManager(self.scope,
                                 Scope(module_qualified_name,
                                       type(m))) as _scope:
            self.module_stack[_scope.module_path] = (module_qualified_name,
                                                     _scope.module_type)
            if not self.is_leaf_module(m, module_qualified_name):
                ret_val = forward(*args, **kwargs)
            else:
                cnt = 0

                def replace_args(x):
                    if isinstance(x, torch.Tensor) and not isinstance(
                            x, TracerTensor):
                        nonlocal cnt
                        cnt += 1
                        out = self.create_proxy(
                            "placeholder",
                            f"{module_qualified_name}_arg_{str(cnt)}", (), {})
                        return out
                    elif isinstance(x, TracerTensor):
                        return x.proxy

                    else:
                        return x

                proxy_args = pytree.tree_map(replace_args, args)
                proxy_kwargs = pytree.tree_map(replace_args, kwargs)
                ret_proxys = self.create_proxy("call_module",
                                               module_qualified_name,
                                               proxy_args, proxy_kwargs)

                r = forward(*args, **kwargs)

                if isinstance(r, list):
                    ret_val = [wrap(t, ret_proxys[i]) for i, t in enumerate(r)]
                elif isinstance(r, tuple):
                    ret_val = tuple(
                        wrap(t, ret_proxys[i]) for i, t in enumerate(r))
                else:
                    ret_val = wrap(r, ret_proxys)

            key, _ = self.module_stack.popitem(last=True)
            assert key == _scope.module_path, f" Unexpected key {key}"

        return ret_val

    def trace(self, root: torch.nn.Module, args: Tuple[Any, ...],
              kwargs: Dict[str, Any]) -> Graph:
        self.root = root
        tracer_cls = getattr(self, "__class__", None)
        self.graph = Graph(tracer_cls=tracer_cls)

        @functools.wraps(_orig_module_call)
        def module_call_wrapper(mod, *args, **kwargs):

            def forward(*args, **kwargs):
                return _orig_module_call(mod, *args, **kwargs)

            return self.call_module(mod, forward, args, kwargs)

        with _Patcher() as patcher:
            patcher.patch_method(torch.nn.Module,
                                 "__call__",
                                 module_call_wrapper,
                                 deduplicate=False)

            root(*args, **kwargs)

        return self.graph

