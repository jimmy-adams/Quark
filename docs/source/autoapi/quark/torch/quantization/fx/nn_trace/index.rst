:orphan:

:py:mod:`quark.torch.quantization.fx.nn_trace`
==============================================

.. py:module:: quark.torch.quantization.fx.nn_trace


Module Contents
---------------

Classes
~~~~~~~

.. autoapisummary::

   quark.torch.quantization.fx.nn_trace.NNModuleTracer




.. py:class:: NNModuleTracer




   Tracer(autowrap_modules=(math,), autowrap_functions=())

   ``Tracer`` is the class that implements the symbolic tracing functionality
   of ``torch.fx.symbolic_trace``. A call to ``symbolic_trace(m)`` is equivalent
   to ``Tracer().trace(m)``.

   Tracer can be subclassed to override various behaviors of the tracing
   process. The different behaviors that can be overridden are described
   in the docstrings of the methods on this class.

   .. py:method:: call_module(m: torch.nn.Module, forward: Callable[Ellipsis, Any], args: Tuple[Any, Ellipsis], kwargs: Dict[str, Any]) -> Any

      Method that specifies the behavior of this ``Tracer`` when it encounters
      a call to an ``nn.Module`` instance.

      By default, the behavior is to check if the called module is a leaf module
      via ``is_leaf_module``. If it is, emit a ``call_module`` node referring to
      ``m`` in the ``Graph``. Otherwise, call the ``Module`` normally, tracing through
      the operations in its ``forward`` function.

      This method can be overridden to--for example--create nested traced
      GraphModules, or any other behavior you would want while tracing across
      ``Module`` boundaries.

      :param m: The module for which a call is being emitted
      :type m: Module
      :param forward: The forward() method of the ``Module`` to be invoked
      :type forward: Callable
      :param args: args of the module callsite
      :type args: Tuple
      :param kwargs: kwargs of the module callsite
      :type kwargs: Dict

      :returns: The return value from the Module call. In the case that a ``call_module``
                node was emitted, this is a ``Proxy`` value. Otherwise, it is whatever
                value was returned from the ``Module`` invocation.


   .. py:method:: trace(root: torch.nn.Module, args: Tuple[Any, Ellipsis], kwargs: Dict[str, Any]) -> torch.fx.graph.Graph

      Trace ``root`` and return the corresponding FX ``Graph`` representation. ``root``
      can either be an ``nn.Module`` instance or a Python callable.

      Note that after this call, ``self.root`` may be different from the ``root`` passed
      in here. For example, when a free function is passed to ``trace()``, we will
      create an ``nn.Module`` instance to use as the root and add embedded constants
      to.


      :param root: Either a ``Module`` or a function to be
                   traced through. Backwards-compatibility for this parameter is
                   guaranteed.
      :type root: Union[Module, Callable]
      :param concrete_args: Concrete arguments that should
                            not be treated as Proxies. This parameter is experimental and
                            its backwards-compatibility is *NOT* guaranteed.
      :type concrete_args: Optional[Dict[str, any]]

      :returns: A ``Graph`` representing the semantics of the passed-in ``root``.



